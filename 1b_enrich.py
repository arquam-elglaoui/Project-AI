"""
PARTIE 1B : ENRICHISSEMENT DES CHANSONS AVEC GPT
=================================================
Ce script utilise GPT-4o-mini pour analyser chaque chanson et en extraire :
  - Themes  (amour, liberte, voyage...)
  - Emotions (joie, tristesse, melancolie...)
  - Ambiance (energique, calme, festif...)
  - Description courte (une phrase resumant la chanson)

Les resultats sont sauvegardes dans enrichments.json.
A executer UNE SEULE FOIS avant la vectorisation (1_vectorize.py).

Cout approximatif : ~0.15$ pour 1872 chansons
Duree approximative : ~35 minutes
"""

# ── Imports ──────────────────────────────────────────────────────────────────
#
# re       : expressions regulieres pour parser le fichier markdown
# json     : lecture/ecriture de enrichments.json
# sys      : acces au systeme (encodage terminal Windows)
# time     : delai entre les appels API pour eviter les rate limits
# Path     : verification de l'existence de fichiers
# load_dotenv : charge OPENAI_API_KEY depuis le fichier .env
# OpenAI   : client officiel de l'API OpenAI pour appeler GPT-4o-mini
import re
import json
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# ── Encodage Windows ─────────────────────────────────────────────────────────
# Meme fix que dans 1_vectorize.py : force l'UTF-8 pour le terminal Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Charge la cle API OpenAI depuis .env
load_dotenv()

# Cree le client OpenAI (utilise automatiquement OPENAI_API_KEY)
client = OpenAI()

# Fichier de sauvegarde des enrichissements
# Si le script est interrompu, il reprendra la ou il en etait
OUTPUT_FILE = "enrichments.json"


# =============================================================================
# FONCTION 1 : Parser le fichier Markdown
# =============================================================================
def parse_songs(file_path="french_songs.md"):
    """
    Extrait toutes les chansons du fichier markdown.
    Meme fonction que dans 1_vectorize.py pour la coherence.

    Retourne : liste de dictionnaires [{title, artist, link, lyrics}, ...]
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    songs = []

    # Regex identique a celle de 1_vectorize.py
    pattern = (
        r'##\s*(\d+)\.\s*(.+?)\n\n'
        r'\*\*Artiste:\*\*\s*(.+?)\n\n'
        r'\*\*Lien:\*\*\s*\[([^\]]+)\]\(([^\)]+)\)\n\n'
        r'### Paroles\n\n'
        r'(.*?)(?=\n---|\n##|\Z)'
    )

    for match in re.finditer(pattern, content, re.DOTALL):
        lyrics = match.group(6).strip()
        lyrics = re.sub(r'\s+', ' ', lyrics)
        songs.append({
            'title':  match.group(2).strip(),
            'artist': match.group(3).strip(),
            'link':   match.group(5).strip(),
            'lyrics': lyrics
        })

    return songs


# =============================================================================
# FONCTION 2 : Analyser une chanson avec GPT-4o-mini
# =============================================================================
def analyze_song(title, artist, lyrics):
    """
    Appelle GPT-4o-mini pour extraire themes, emotions et ambiance d'une chanson.

    Parametres :
      - title  : titre de la chanson
      - artist : nom de l'artiste
      - lyrics : paroles completes

    Retourne : dictionnaire avec themes_fr/en, emotions_fr/en, ambiance_fr/en,
               description_fr/en

    On utilise GPT-4o-mini car :
      - Il est tres economique (~0.00008$ par chanson)
      - Il est bon pour l'analyse de texte structure
      - Il suit bien les instructions de format JSON
    """
    # On envoie seulement les 500 premiers caracteres pour limiter les couts
    # (le titre + artiste donne deja beaucoup de contexte)
    lyrics_short = lyrics[:500]

    # Le prompt demande a GPT de retourner un JSON structure
    # On specifie la structure exacte attendue + les regles a suivre
    prompt = f"""Analyse cette chanson et retourne un JSON avec exactement cette structure :
{{
  "themes_fr": ["theme1", "theme2", "theme3"],
  "themes_en": ["theme1", "theme2", "theme3"],
  "emotions_fr": ["emotion1", "emotion2"],
  "emotions_en": ["emotion1", "emotion2"],
  "ambiance_fr": "description courte de l'ambiance en francais",
  "ambiance_en": "short mood description in english",
  "description_fr": "une phrase decrivant la chanson en francais",
  "description_en": "one sentence describing the song in english"
}}

Chanson : "{title}" par {artist}
Paroles : {lyrics_short}

Regles :
- 2 a 5 themes maximum (amour, liberte, nostalgie, voyage, solitude, famille, reve, nuit, fete, espoir, rupture, mort, jeunesse, revolte, nature, ville, danse, guerre, amitie, argent...)
- 2 a 3 emotions maximum (joie, tristesse, melancolie, colere, espoir, passion, douceur, fierte, angoisse, serenite, euphorie, nostalgie, desespoir, tendresse...)
- Retourne UNIQUEMENT le JSON, rien d'autre."""

    # Appel a l'API OpenAI
    # temperature=0.3 : reponses coherentes et reproductibles (pas trop creatives)
    # max_tokens=300  : limite la taille de la reponse (economie de tokens)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=300
    )

    # Extraire le texte de la reponse
    text = response.choices[0].message.content.strip()

    # GPT ajoute parfois des backticks ```json ... ``` autour du JSON
    # On les retire pour pouvoir parser le JSON correctement
    if text.startswith("```"):
        text = re.sub(r'^```\w*\n?', '', text)
        text = re.sub(r'\n?```$', '', text)

    # Parse le JSON et retourne le dictionnaire Python
    return json.loads(text)


# =============================================================================
# FONCTION PRINCIPALE : Enrichir toutes les chansons
# =============================================================================
def enrich():
    """
    Orchestre l'enrichissement de toutes les chansons :
      1. Charge les chansons depuis french_songs.md
      2. Charge les enrichissements existants (reprise si interrompu)
      3. Appelle GPT-4o-mini pour chaque chanson non encore analysee
      4. Sauvegarde incrementalement dans enrichments.json
    """
    print("=" * 60)
    print("  ENRICHISSEMENT DES CHANSONS AVEC GPT")
    print("=" * 60)

    # ── Etape 1 : Charger les chansons ──────────────────────────────────────
    print("\n1/3 Chargement des chansons...")
    songs = parse_songs()
    print(f"    {len(songs)} chansons chargees\n")

    # ── Charger les enrichissements existants ────────────────────────────────
    # Si le script a ete interrompu, on reprend la ou on en etait
    # Les enrichissements deja faits sont gardes, on ne les refait pas
    enrichments = {}
    if Path(OUTPUT_FILE).exists():
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            enrichments = json.load(f)
        print(f"    {len(enrichments)} enrichissements deja existants (reprise)\n")

    # ── Etape 2 : Analyser chaque chanson ────────────────────────────────────
    print("2/3 Analyse des chansons avec GPT-4o-mini...")
    print("    (Cela peut prendre 10-15 minutes)\n")

    total = len(songs)
    errors = 0

    for i, song in enumerate(songs):
        # Cle unique pour identifier chaque chanson
        key = f"{song['title']} - {song['artist']}"

        # Si deja analysee, on passe a la suivante
        if key in enrichments:
            continue

        try:
            # Appel a GPT-4o-mini
            result = analyze_song(song['title'], song['artist'], song['lyrics'])

            # Stocker le resultat avec les infos de la chanson
            enrichments[key] = {
                'title':  song['title'],
                'artist': song['artist'],
                'link':   song['link'],
                **result  # Ajoute themes, emotions, ambiance, description
            }

            # Afficher la progression
            done = len(enrichments)
            pct = done / total * 100
            print(f"    [{done}/{total}] ({pct:.0f}%) {song['title']} - {song['artist']}")

        except Exception as e:
            errors += 1
            print(f"    [ERREUR] {song['title']} - {song['artist']}: {e}")

            # En cas d'erreur, on met des valeurs vides par defaut
            # (pour ne pas re-essayer cette chanson a la prochaine execution)
            enrichments[key] = {
                'title':  song['title'],
                'artist': song['artist'],
                'link':   song['link'],
                'themes_fr': [], 'themes_en': [],
                'emotions_fr': [], 'emotions_en': [],
                'ambiance_fr': '', 'ambiance_en': '',
                'description_fr': '', 'description_en': ''
            }

        # Sauvegarde intermediaire toutes les 20 chansons
        # Permet de reprendre en cas d'interruption sans tout refaire
        if len(enrichments) % 20 == 0:
            with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                json.dump(enrichments, f, ensure_ascii=False, indent=2)

        # Petit delai de 100ms entre chaque appel API
        # Evite de depasser les rate limits d'OpenAI (limite de requetes/minute)
        time.sleep(0.1)

    # ── Etape 3 : Sauvegarde finale ─────────────────────────────────────────
    print("\n3/3 Sauvegarde des enrichissements...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(enrichments, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print(f"  TERMINE !")
    print(f"  {len(enrichments)} chansons enrichies ({errors} erreurs)")
    print(f"  Fichier : {OUTPUT_FILE}")
    print(f"{'=' * 60}")
    print(f"\nProchaine etape : python 1_vectorize.py")


# Point d'entree
if __name__ == "__main__":
    enrich()
