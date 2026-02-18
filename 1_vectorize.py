"""
PARTIE 1 : VECTORISATION DES CHANSONS
=====================================
Ce script transforme toutes les chansons en vecteurs (embeddings)
et les stocke dans une base de données vectorielle (FAISS).

À exécuter UNE SEULE FOIS avant d'utiliser l'application.
"""

# re     : outil pour chercher des motifs dans du texte (on l'utilise pour parser le markdown)
# json   : outil pour sauvegarder des données dans un fichier .json
# sys/io : outils système pour gérer l'encodage des emojis sur Windows
# Path   : outil pour créer des dossiers
import re
import json
import sys
import io
from pathlib import Path

# load_dotenv      : charge le fichier .env pour lire la clé API OpenAI
# OpenAIEmbeddings : le modèle d'IA qui transforme du texte en vecteurs
# FAISS            : la base de données vectorielle qui stocke et cherche les vecteurs
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Windows ne sait pas afficher les emojis par défaut dans le terminal
# Ces 2 lignes forcent l'encodage UTF-8 pour que les emojis s'affichent correctement
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Lit le fichier .env et charge OPENAI_API_KEY en mémoire
# OpenAI va l'utiliser automatiquement pour s'authentifier
load_dotenv()


def parse_songs(file_path="french_songs.md"):
    """Lit le fichier markdown et extrait toutes les chansons."""

    # Ouvre le fichier et lit tout le contenu d'un seul coup
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    songs = []

    # Motif de recherche (regex) qui décrit la structure d'une chanson dans le markdown :
    #   ## 1. La petite mort       → titre
    #   **Artiste:** Cœur de pirate → artiste
    #   **Lien:** [...]             → lien
    #   ### Paroles                 → paroles
    pattern = r'##\s*(\d+)\.\s*(.+?)\n\n\*\*Artiste:\*\*\s*(.+?)\n\n\*\*Lien:\*\*\s*\[([^\]]+)\]\(([^\)]+)\)\n\n### Paroles\n\n(.*?)(?=\n---|\n##|\Z)'

    # Parcourt tout le fichier et trouve chaque chanson qui correspond au motif
    for match in re.finditer(pattern, content, re.DOTALL):

        lyrics = match.group(6).strip()

        # Remplace tous les sauts de ligne par un espace pour avoir un texte propre sur une seule ligne
        lyrics = re.sub(r'\s+', ' ', lyrics)

        # Ajoute la chanson dans la liste avec ses 4 informations
        songs.append({
            'title':  match.group(2).strip(),
            'artist': match.group(3).strip(),
            'link':   match.group(5).strip(),
            'lyrics': lyrics
        })

    return songs


def vectorize():
    """Vectorise toutes les chansons et les sauvegarde dans FAISS."""

    # ── ÉTAPE 1 : Charger les chansons ───────────────────────────────────────
    print("📚 Étape 1/3 : Chargement des chansons...")

    # Appelle parse_songs() pour récupérer la liste des 1872 chansons
    songs = parse_songs()
    print(f"   ✅ {len(songs)} chansons chargées\n")

    # ── ÉTAPE 2 : Préparer les textes et métadonnées ─────────────────────────
    print("🔧 Étape 2/3 : Préparation des documents...")

    # Crée le modèle d'IA qui va transformer le texte en vecteurs
    # "text-embedding-3-large" = meilleur modèle OpenAI pour ça (vecteurs de 3072 nombres)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    texts = []      # Contiendra les textes complets à vectoriser
    metadatas = []  # Contiendra les infos à afficher dans les résultats (titre, artiste, lien)

    for song in songs:
        # On enrichit le texte avec le titre et l'artiste EN PLUS des paroles
        # Ainsi la recherche fonctionne même si l'utilisateur tape un bout de titre ou un nom d'artiste
        text = f"Titre: {song['title']}\nArtiste: {song['artist']}\nParoles: {song['lyrics']}"
        texts.append(text)

        # Les métadonnées voyagent avec chaque vecteur : quand on trouve un vecteur similaire,
        # on peut aussitôt afficher le titre, l'artiste et le lien correspondants
        metadatas.append({
            'title':  song['title'],
            'artist': song['artist'],
            'link':   song['link']
        })

    print(f"   ✅ {len(texts)} documents préparés\n")

    # ── ÉTAPE 3 : Vectoriser et sauvegarder ──────────────────────────────────
    print("💾 Étape 3/3 : Vectorisation et sauvegarde dans FAISS...")
    print("   ⏳ Cette étape appelle l'API OpenAI, elle peut durer quelques minutes...\n")

    # C'est la ligne la plus importante du projet !
    # Pour chaque texte dans `texts`, OpenAI produit un vecteur de 3072 nombres
    # puis FAISS stocke tous ces vecteurs avec leurs métadonnées associées
    # Exemple : "Titre: Je vole\nParoles: Mes chers parents..." → [0.12, -0.45, 0.78, ...]
    vectorstore = FAISS.from_texts(texts, embedding=embeddings, metadatas=metadatas)

    # Crée le dossier vector_store/ s'il n'existe pas encore (exist_ok évite une erreur si déjà créé)
    Path("vector_store").mkdir(exist_ok=True)

    # Sauvegarde la base vectorielle sur le disque
    # Sans cette ligne, tout serait perdu à la fermeture du script
    vectorstore.save_local("vector_store")

    # Sauvegarde aussi un fichier metadata.json lisible par un humain
    # L'application 2_app.py l'utilise pour afficher le compteur "1872 chansons" dans la sidebar
    metadata_dict = {
        i: {'title': s['title'], 'artist': s['artist'], 'link': s['link']}
        for i, s in enumerate(songs, 1)
    }
    with open("vector_store/metadata.json", 'w', encoding='utf-8') as f:
        json.dump(metadata_dict, f, ensure_ascii=False, indent=2)

    print(f"   ✅ Base vectorielle sauvegardée dans vector_store/\n")
    print("🎉 Vectorisation terminée ! Lancez maintenant l'application avec :")
    print("   streamlit run 2_app.py")


# Lance vectorize() seulement si on exécute ce fichier directement (python 1_vectorize.py)
# Si ce fichier était importé depuis un autre script, cette ligne ne s'exécuterait pas
if __name__ == "__main__":
    vectorize()
