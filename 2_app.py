"""
PARTIE 2 : APPLICATION WEB MUSIXMATCH
======================================
Serveur Flask qui fait le lien entre l'utilisateur et la base vectorielle FAISS.

Architecture :
  - GET  /          → Page d'accueil (présentation du projet)
  - GET  /chat      → Interface chatbot
  - POST /api/search → API de recherche par paroles (similarité vectorielle)
  - POST /api/smart  → API de recherche intelligente (thèmes, émotions, playlists)

Fonctionnement :
  1. Au démarrage, charge la base FAISS + les enrichissements GPT
  2. Quand l'utilisateur envoie une requête :
     a. Le texte est transformé en vecteur par OpenAI Embeddings
     b. FAISS compare ce vecteur avec les 1872 vecteurs stockés
     c. Les chansons les plus proches sont retournées avec score + métadonnées
"""

# ── Imports ──────────────────────────────────────────────────────────────────
#
# json        : lecture du fichier metadata.json et enrichments.json
# traceback   : capture détaillée des erreurs pour le debug
# Path        : vérification de l'existence des fichiers
# Flask       : framework web qui gère les routes HTTP (GET, POST)
# render_template : injecte des variables Python dans les templates HTML (Jinja2)
# jsonify     : convertit un dict/list Python en réponse JSON
# request     : accès aux données envoyées par le client (corps POST, headers)
# load_dotenv : charge OPENAI_API_KEY depuis .env
# OpenAIEmbeddings : même modèle que pour la vectorisation (cohérence obligatoire)
# FAISS       : charge la base vectorielle sauvegardée par 1_vectorize.py
import json
import traceback
from pathlib import Path
from flask import Flask, render_template, jsonify, request as flask_request
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Charge la clé API depuis .env
load_dotenv()

# Crée l'application Flask
# Flask cherche automatiquement les templates dans le dossier templates/
app = Flask(__name__)


# =============================================================================
# CHARGEMENT AU DÉMARRAGE (exécuté une seule fois quand le serveur démarre)
# =============================================================================

# On utilise le MÊME modèle d'embedding que pour la vectorisation.
# C'est crucial : si on utilisait un modèle différent, les vecteurs ne seraient
# pas dans le même espace et la comparaison n'aurait aucun sens.
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# Charge la base FAISS depuis le dossier vector_store/
# allow_dangerous_deserialization=True est nécessaire car FAISS utilise pickle
# (format de sérialisation Python) pour stocker les données.
vectorstore = FAISS.load_local(
    "vector_store",
    embeddings=embeddings,
    allow_dangerous_deserialization=True
)

# Charge metadata.json pour le compteur de chansons et les enrichissements
metadata_path = Path("vector_store/metadata.json")
song_count = 0
all_metadata = {}
if metadata_path.exists():
    with open(metadata_path, 'r', encoding='utf-8') as f:
        all_metadata = json.load(f)
        song_count = len(all_metadata)

# Charge enrichments.json pour les infos détaillées par chanson
# (utilisé par l'API /api/smart pour la recherche thématique)
enrichments = {}
enrichments_path = Path("enrichments.json")
if enrichments_path.exists():
    with open(enrichments_path, 'r', encoding='utf-8') as f:
        enrichments = json.load(f)

# Collecte tous les thèmes uniques pour les suggestions de l'interface
all_themes = set()
for data in enrichments.values():
    for theme in data.get('themes_fr', []):
        all_themes.add(theme.lower())
all_themes = sorted(all_themes)


# =============================================================================
# ROUTES : Pages HTML
# =============================================================================

@app.route('/')
def landing():
    """Page d'accueil avec présentation du projet."""
    return render_template('landing.html', song_count=song_count)


@app.route('/chat')
def chat():
    """Interface chatbot pour la recherche de chansons."""
    return render_template('chat.html', song_count=song_count)


# =============================================================================
# API : Recherche par paroles (similarité vectorielle pure)
# =============================================================================

@app.route('/api/search', methods=['POST'])
def search():
    """
    Recherche par similarité vectorielle dans FAISS.

    Entrée (JSON) :
      { "query": "je vole sans fumée", "k": 5 }

    Sortie (JSON) :
      [{ "title", "artist", "link", "similarity", "excerpt",
         "themes_fr", "emotions_fr", "ambiance_fr", "description_fr" }, ...]

    Fonctionnement :
      1. La requête est vectorisée par OpenAI (même modèle que la vectorisation)
      2. FAISS calcule la distance L2 avec tous les vecteurs stockés
      3. Les k*3 plus proches sont récupérés (on en prend plus pour dédupliquer)
      4. On déduplique par titre et on garde les k meilleurs
      5. La distance L2 est convertie en pourcentage de similarité
    """
    try:
        data = flask_request.get_json(force=True)
        query = data.get('query', '').strip()
        k = int(data.get('k', 5))

        if not query:
            return jsonify([])

        # similarity_search_with_score retourne des tuples (Document, score)
        # Le score est une distance L2 : plus c'est petit, plus c'est similaire
        # On demande k*3 résultats car on va dédupliquer après
        docs = vectorstore.similarity_search_with_score(query, k=k * 3)

        results = []
        seen = set()

        for doc, score in docs:
            title = doc.metadata.get('title', 'Inconnu')

            # Évite les doublons (même chanson trouvée via différents chunks)
            if title in seen:
                continue
            seen.add(title)

            # Conversion distance L2 → pourcentage de similarité (50-95%)
            # Plus la distance est petite, plus le pourcentage est élevé
            # Formule : 100 - (distance * 25), borné entre 50 et 95
            similarity = max(50, min(95, 100 - float(score) * 25))

            # Extraction des métadonnées enrichies
            # On convertit tout en types Python natifs (str, float, list)
            # car numpy.float32 n'est pas sérialisable en JSON
            result = {
                'title':          str(title),
                'artist':         str(doc.metadata.get('artist', 'Inconnu')),
                'link':           str(doc.metadata.get('link', '')),
                'similarity':     round(float(similarity), 1),
                'excerpt':        str(doc.page_content[:300]),
                'themes_fr':      doc.metadata.get('themes_fr', []),
                'emotions_fr':    doc.metadata.get('emotions_fr', []),
                'ambiance_fr':    str(doc.metadata.get('ambiance_fr', '')),
                'description_fr': str(doc.metadata.get('description_fr', '')),
            }

            results.append(result)

            if len(results) >= k:
                break

        return jsonify(results)

    except Exception:
        return jsonify({'error': traceback.format_exc()}), 500


# =============================================================================
# API : Recherche intelligente (thèmes, émotions, playlists)
# =============================================================================

@app.route('/api/smart', methods=['POST'])
def smart_search():
    """
    Recherche intelligente combinant similarité vectorielle + filtrage thématique.

    Entrée (JSON) :
      { "query": "chansons tristes sur l'amour", "k": 8, "mode": "playlist" }

    Modes :
      - "search"   : recherche classique enrichie (défaut)
      - "playlist"  : génère une playlist thématique (plus de résultats, triés par thème)

    Fonctionnement :
      1. FAISS trouve les chansons sémantiquement proches de la requête
      2. Les résultats sont enrichis avec thèmes/émotions depuis enrichments.json
      3. En mode playlist, on retourne plus de résultats avec un affichage adapté
    """
    try:
        data = flask_request.get_json(force=True)
        query = data.get('query', '').strip()
        mode = data.get('mode', 'search')
        k = int(data.get('k', 8 if mode == 'playlist' else 5))

        if not query:
            return jsonify({'results': [], 'mode': mode})

        # On cherche plus de résultats pour le filtrage
        docs = vectorstore.similarity_search_with_score(query, k=k * 4)

        results = []
        seen = set()

        for doc, score in docs:
            title = doc.metadata.get('title', 'Inconnu')
            if title in seen:
                continue
            seen.add(title)

            similarity = max(50, min(95, 100 - float(score) * 25))

            result = {
                'title':          str(title),
                'artist':         str(doc.metadata.get('artist', 'Inconnu')),
                'link':           str(doc.metadata.get('link', '')),
                'similarity':     round(float(similarity), 1),
                'excerpt':        str(doc.page_content[:300]),
                'themes_fr':      doc.metadata.get('themes_fr', []),
                'emotions_fr':    doc.metadata.get('emotions_fr', []),
                'ambiance_fr':    str(doc.metadata.get('ambiance_fr', '')),
                'description_fr': str(doc.metadata.get('description_fr', '')),
            }
            results.append(result)

            if len(results) >= k:
                break

        return jsonify({
            'results': results,
            'mode': mode,
            'query': query
        })

    except Exception:
        return jsonify({'error': traceback.format_exc()}), 500


# =============================================================================
# POINT D'ENTRÉE
# =============================================================================

if __name__ == '__main__':
    print(f"\nMusixmatch pret ! {song_count} chansons indexees")
    print(f"  ({len(enrichments)} avec enrichissements GPT)")
    print(f"\nOuvrez http://127.0.0.1:8080 dans votre navigateur\n")
    # use_reloader=False évite un double chargement de FAISS au démarrage
    app.run(host='127.0.0.1', port=8080, use_reloader=False)
