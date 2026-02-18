"""
PARTIE 1 : VECTORISATION DES CHANSONS (avec enrichissements GPT)
=================================================================
Ce script transforme toutes les chansons en vecteurs (embeddings)
et les stocke dans une base de données vectorielle (FAISS).

NOUVEAU : Intègre les enrichissements de enrichments.json (thèmes,
émotions, ambiance) pour permettre la recherche sémantique par
thème/émotion en plus de la recherche par paroles.

Pipeline : french_songs.md + enrichments.json → OpenAI Embeddings → FAISS

À exécuter UNE SEULE FOIS (ou après chaque modification des données).
"""

# ── Imports ──────────────────────────────────────────────────────────────────
#
# re          : expressions régulières pour parser le fichier markdown
# json        : lecture/écriture de fichiers JSON (enrichments.json, metadata.json)
# sys         : accès au système (encodage terminal Windows)
# Path        : manipulation de chemins de fichiers (création de dossiers)
# load_dotenv : charge les variables d'environnement depuis le fichier .env
#               (notamment OPENAI_API_KEY utilisée par OpenAI)
# OpenAIEmbeddings : modèle d'IA qui transforme du texte en vecteurs numériques
#                    On utilise "text-embedding-3-large" (vecteurs de 3072 dimensions)
# FAISS       : base de données vectorielle de Facebook AI Research
#               Stocke les vecteurs et permet une recherche ultra-rapide par similarité
import re
import json
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# ── Encodage Windows ─────────────────────────────────────────────────────────
# Le terminal Windows (cmd/PowerShell) utilise cp1252 par défaut, ce qui fait
# planter Python quand il essaie d'afficher des caractères spéciaux (emojis, accents).
# On force l'encodage UTF-8 pour éviter les UnicodeEncodeError.
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ── Chargement de la clé API ────────────────────────────────────────────────
# load_dotenv() lit le fichier .env à la racine du projet et charge
# OPENAI_API_KEY dans les variables d'environnement.
# OpenAI l'utilise automatiquement pour authentifier les appels API.
load_dotenv()


# =============================================================================
# FONCTION 1 : Parser le fichier Markdown
# =============================================================================
def parse_songs(file_path="french_songs.md"):
    """
    Lit french_songs.md et extrait chaque chanson dans un dictionnaire.

    Le fichier a cette structure pour chaque chanson :
        ## 1. Titre de la chanson
        **Artiste:** Nom de l'artiste
        **Lien:** [texte](url)
        ### Paroles
        Les paroles ici...
        ---

    Retourne : liste de dictionnaires [{title, artist, link, lyrics}, ...]
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    songs = []

    # Cette regex capture les 6 groupes d'une chanson :
    #   (1) numéro  (2) titre  (3) artiste  (4) texte du lien  (5) URL  (6) paroles
    # re.DOTALL permet au . de matcher les sauts de ligne dans les paroles
    pattern = (
        r'##\s*(\d+)\.\s*(.+?)\n\n'           # ## 1. Titre
        r'\*\*Artiste:\*\*\s*(.+?)\n\n'        # **Artiste:** Nom
        r'\*\*Lien:\*\*\s*\[([^\]]+)\]'        # **Lien:** [texte]
        r'\(([^\)]+)\)\n\n'                    # (url)
        r'### Paroles\n\n'                     # ### Paroles
        r'(.*?)(?=\n---|\n##|\Z)'              # Tout le texte jusqu'au prochain séparateur
    )

    for match in re.finditer(pattern, content, re.DOTALL):
        lyrics = match.group(6).strip()
        # Normalise les espaces : remplace tous les sauts de ligne et espaces
        # multiples par un seul espace (texte plus propre pour l'embedding)
        lyrics = re.sub(r'\s+', ' ', lyrics)

        songs.append({
            'title':  match.group(2).strip(),
            'artist': match.group(3).strip(),
            'link':   match.group(5).strip(),
            'lyrics': lyrics
        })

    return songs


# =============================================================================
# FONCTION 2 : Charger les enrichissements GPT
# =============================================================================
def load_enrichments(file_path="enrichments.json"):
    """
    Charge le fichier enrichments.json généré par 1b_enrich.py.

    Ce fichier contient pour chaque chanson :
      - themes_fr/en   : ["amour", "nostalgie", ...]
      - emotions_fr/en : ["tristesse", "mélancolie", ...]
      - ambiance_fr/en : "douce et mélancolique"
      - description_fr/en : "Une chanson sur le souvenir d'un amour passé"

    Retourne : dictionnaire indexé par "Titre - Artiste"
    """
    path = Path(file_path)
    if not path.exists():
        print("    [!] enrichments.json introuvable, vectorisation sans enrichissements")
        return {}

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"    {len(data)} enrichissements charges depuis {file_path}")
    return data


# =============================================================================
# FONCTION 3 : Construire le texte enrichi pour chaque chanson
# =============================================================================
def build_enriched_text(song, enrichment):
    """
    Construit le texte qui sera vectorisé pour une chanson.

    AVANT (v1) : juste "Titre + Artiste + Paroles"
    MAINTENANT (v2) : on ajoute thèmes, émotions, ambiance et description

    Pourquoi ? Parce que les embeddings capturent le SENS du texte.
    En ajoutant "Thèmes: amour, nostalgie" dans le texte, le vecteur
    résultant sera proche des requêtes comme "chansons sur l'amour".

    Paramètres :
      - song : dict avec title, artist, lyrics
      - enrichment : dict avec themes_fr, emotions_fr, etc. (peut être vide)

    Retourne : le texte complet à vectoriser
    """
    parts = [
        f"Titre: {song['title']}",
        f"Artiste: {song['artist']}",
    ]

    if enrichment:
        # On ajoute les thèmes en français ET anglais pour que la recherche
        # fonctionne dans les deux langues
        themes = enrichment.get('themes_fr', []) + enrichment.get('themes_en', [])
        if themes:
            parts.append(f"Themes: {', '.join(themes)}")

        emotions = enrichment.get('emotions_fr', []) + enrichment.get('emotions_en', [])
        if emotions:
            parts.append(f"Emotions: {', '.join(emotions)}")

        ambiance_fr = enrichment.get('ambiance_fr', '')
        ambiance_en = enrichment.get('ambiance_en', '')
        if ambiance_fr:
            parts.append(f"Ambiance: {ambiance_fr}")
        if ambiance_en:
            parts.append(f"Mood: {ambiance_en}")

        desc_fr = enrichment.get('description_fr', '')
        if desc_fr:
            parts.append(f"Description: {desc_fr}")

    parts.append(f"Paroles: {song['lyrics']}")

    return "\n".join(parts)


# =============================================================================
# FONCTION PRINCIPALE : Vectoriser et sauvegarder
# =============================================================================
def vectorize():
    """
    Orchestre tout le processus de vectorisation :
      1. Charge les chansons depuis french_songs.md
      2. Charge les enrichissements depuis enrichments.json
      3. Construit les textes enrichis
      4. Appelle OpenAI Embeddings pour créer les vecteurs
      5. Stocke tout dans FAISS + sauvegarde metadata.json
    """
    print("=" * 60)
    print("  VECTORISATION DES CHANSONS")
    print("=" * 60)

    # ── Etape 1 : Charger les chansons ──────────────────────────────────────
    print("\n1/4 Chargement des chansons...")
    songs = parse_songs()
    print(f"    {len(songs)} chansons chargees\n")

    # ── Etape 2 : Charger les enrichissements GPT ───────────────────────────
    print("2/4 Chargement des enrichissements GPT...")
    enrichments = load_enrichments()
    enriched_count = 0
    print()

    # ── Etape 3 : Preparer les textes et metadonnees ────────────────────────
    print("3/4 Preparation des documents enrichis...")

    # Le modele d'embedding d'OpenAI : text-embedding-3-large
    # Il transforme n'importe quel texte en un vecteur de 3072 nombres decimaux.
    # Deux textes au sens similaire auront des vecteurs proches dans cet espace.
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    texts = []      # Les textes complets a vectoriser
    metadatas = []  # Les infos affichees dans les resultats (titre, artiste, lien, themes...)

    for song in songs:
        # Cle pour retrouver l'enrichissement correspondant
        key = f"{song['title']} - {song['artist']}"
        enrichment = enrichments.get(key, {})

        if enrichment:
            enriched_count += 1

        # Construire le texte enrichi (titre + artiste + themes + emotions + paroles)
        text = build_enriched_text(song, enrichment)
        texts.append(text)

        # Les metadonnees sont stockees a cote de chaque vecteur dans FAISS.
        # Quand on trouve un vecteur similaire, on recupere directement ces infos.
        metadata = {
            'title':  song['title'],
            'artist': song['artist'],
            'link':   song['link'],
        }

        # Ajouter les enrichissements aux metadonnees pour l'affichage
        if enrichment:
            metadata['themes_fr']      = enrichment.get('themes_fr', [])
            metadata['themes_en']      = enrichment.get('themes_en', [])
            metadata['emotions_fr']    = enrichment.get('emotions_fr', [])
            metadata['emotions_en']    = enrichment.get('emotions_en', [])
            metadata['ambiance_fr']    = enrichment.get('ambiance_fr', '')
            metadata['description_fr'] = enrichment.get('description_fr', '')

        metadatas.append(metadata)

    print(f"    {len(texts)} documents prepares ({enriched_count} avec enrichissements GPT)\n")

    # ── Etape 4 : Vectoriser et sauvegarder dans FAISS ──────────────────────
    print("4/4 Vectorisation avec OpenAI et sauvegarde dans FAISS...")
    print("    (Appel API OpenAI, peut durer quelques minutes...)\n")

    # C'est LA ligne cle du projet RAG :
    # Pour chaque texte, OpenAI calcule un vecteur de 3072 dimensions.
    # FAISS stocke ces vecteurs dans un index optimise pour la recherche rapide.
    # Quand l'utilisateur cherchera, sa requete sera aussi vectorisee et comparee.
    vectorstore = FAISS.from_texts(texts, embedding=embeddings, metadatas=metadatas)

    # Creer le dossier de sortie
    Path("vector_store").mkdir(exist_ok=True)

    # Sauvegarder la base vectorielle sur disque (index FAISS + metadonnees)
    vectorstore.save_local("vector_store")

    # Sauvegarder aussi un metadata.json lisible pour l'application web
    metadata_dict = {}
    for i, song in enumerate(songs, 1):
        key = f"{song['title']} - {song['artist']}"
        enrichment = enrichments.get(key, {})
        metadata_dict[str(i)] = {
            'title':       song['title'],
            'artist':      song['artist'],
            'link':        song['link'],
            'themes_fr':   enrichment.get('themes_fr', []),
            'emotions_fr': enrichment.get('emotions_fr', []),
            'ambiance_fr': enrichment.get('ambiance_fr', ''),
            'description_fr': enrichment.get('description_fr', ''),
        }

    with open("vector_store/metadata.json", 'w', encoding='utf-8') as f:
        json.dump(metadata_dict, f, ensure_ascii=False, indent=2)

    print(f"    Base vectorielle sauvegardee dans vector_store/\n")
    print("=" * 60)
    print(f"  TERMINE ! {len(songs)} chansons vectorisees")
    print(f"  ({enriched_count} enrichies avec themes/emotions)")
    print("=" * 60)
    print("\nProchaine etape : python 2_app.py")


# Point d'entree : execute vectorize() uniquement si on lance ce fichier directement
# (pas quand il est importe par un autre script)
if __name__ == "__main__":
    vectorize()
