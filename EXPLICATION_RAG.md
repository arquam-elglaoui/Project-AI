# Explication du Projet Musixmatch - Recherche de Chansons par RAG

## Objectif du Projet

Creer un chatbot intelligent qui permet de :
1. **Retrouver une chanson** en tapant quelques paroles dont on se souvient
2. **Chercher par theme ou emotion** ("chansons sur la liberte", "quelque chose de melancolique")
3. **Generer des playlists** thematiques ("playlist de chansons d'amour")

Le tout base sur la technique **RAG** (Retrieval-Augmented Generation).

---

## Qu'est-ce que le RAG ?

**RAG = Retrieval-Augmented Generation** (Generation Augmentee par Recuperation)

C'est une technique qui combine :
1. **La recherche** dans une base de donnees (Retrieval)
2. **L'intelligence artificielle** pour comprendre le sens (Augmented)
3. **La generation** de reponses pertinentes (Generation)

### Analogie Simple

Imaginez une bibliotheque geante :
- **Sans RAG** : Vous devez lire tous les livres pour trouver une information
- **Avec RAG** : Vous avez un assistant intelligent qui :
  1. Comprend votre question (meme si elle est vague)
  2. Cherche rapidement dans tous les livres
  3. Vous donne les meilleures reponses

### Difference avec une recherche classique

| Recherche classique (mots-cles) | Recherche RAG (semantique) |
|--------------------------------|---------------------------|
| Cherche les mots exacts | Comprend le **sens** |
| "je vole" ne trouve pas "je m'envole" | "je vole" trouve "je m'envole" |
| Ne comprend pas les themes | "chanson triste" fonctionne |
| Pas de contexte | Comprend le contexte |

---

## Architecture du Projet

Le projet est organise en **3 parties** executees dans l'ordre :

```
PARTIE 1B (une seule fois)     PARTIE 1 (une seule fois)     PARTIE 2 (serveur web)
┌─────────────────────┐       ┌──────────────────────┐      ┌──────────────────────┐
│  1b_enrich.py       │       │  1_vectorize.py      │      │  2_app.py            │
│                     │       │                      │      │                      │
│  french_songs.md    │       │  french_songs.md     │      │  Charge FAISS        │
│       ↓             │       │  + enrichments.json  │      │       ↓              │
│  GPT-4o-mini        │       │       ↓              │      │  Requete utilisateur │
│  (analyse chaque    │       │  OpenAI Embeddings   │      │       ↓              │
│   chanson)          │──────>│  (text-embedding-    │      │  Vectorisation       │
│       ↓             │       │   3-large)           │      │       ↓              │
│  enrichments.json   │       │       ↓              │      │  Comparaison FAISS   │
│  (themes, emotions) │       │  FAISS (stockage)    │      │       ↓              │
└─────────────────────┘       │       ↓              │      │  Resultats + scores  │
                              │  vector_store/       │      └──────────────────────┘
                              └──────────────────────┘
```

---

## PARTIE 1B : Enrichissement GPT (1b_enrich.py)

### But
Analyser chaque chanson avec GPT-4o-mini pour en extraire des metadonnees semantiques : themes, emotions, ambiance et description.

### Pourquoi ?
Sans enrichissement, la recherche ne fonctionne que par paroles. Avec l'enrichissement, on peut chercher par theme ("chansons sur la liberte") ou emotion ("melancolique") car ces mots sont ajoutes au texte qui sera vectorise.

### Comment ca marche

```
Pour chaque chanson :
  1. On envoie le titre + artiste + 500 premiers caracteres des paroles a GPT-4o-mini
  2. GPT retourne un JSON structure avec :
     - themes_fr/en : ["amour", "nostalgie", "voyage"]
     - emotions_fr/en : ["tristesse", "melancolie"]
     - ambiance_fr/en : "douce et melancolique"
     - description_fr/en : "Une chanson sur le souvenir d'un amour passe"
  3. On sauvegarde le tout dans enrichments.json
```

### Code explique ligne par ligne

```python
# On envoie seulement les 500 premiers caracteres pour limiter les couts
lyrics_short = lyrics[:500]

# Appel a GPT-4o-mini avec un prompt structure
response = client.chat.completions.create(
    model="gpt-4o-mini",          # Modele economique mais efficace
    messages=[{"role": "user", "content": prompt}],
    temperature=0.3,               # Basse temperature = reponses plus coherentes
    max_tokens=300                 # Limite la taille de la reponse
)

# On parse le JSON retourne par GPT
result = json.loads(response.choices[0].message.content)
```

### Exemple de resultat

Pour "Ne me quitte pas" de Jacques Brel :
```json
{
  "themes_fr": ["amour", "rupture", "supplique"],
  "themes_en": ["love", "breakup", "plea"],
  "emotions_fr": ["desespoir", "passion"],
  "emotions_en": ["despair", "passion"],
  "ambiance_fr": "intense et suppliante",
  "ambiance_en": "intense and pleading",
  "description_fr": "Une supplique desesperee pour retenir l'etre aime",
  "description_en": "A desperate plea to keep a loved one from leaving"
}
```

### Chiffres cles
- 1872 chansons analysees
- ~35 minutes de traitement
- Cout : ~0.15$ (GPT-4o-mini est tres economique)
- Sauvegarde incrementale toutes les 20 chansons (reprise possible si interruption)

---

## PARTIE 1 : Vectorisation (1_vectorize.py)

### But
Transformer chaque chanson en un vecteur numerique (liste de 3072 nombres) et stocker le tout dans une base FAISS.

### Qu'est-ce qu'un vecteur (embedding) ?

Un embedding est une representation numerique du **sens** d'un texte.

```
"Je t'aime"      → [0.82, -0.15, 0.43, 0.67, ...]  (3072 nombres)
"I love you"     → [0.80, -0.14, 0.45, 0.65, ...]  (tres proche !)
"Il fait beau"   → [-0.23, 0.56, -0.12, 0.34, ...] (tres different)
```

Deux textes au sens similaire auront des vecteurs proches dans l'espace a 3072 dimensions.

### Comment ca marche (avec enrichissements)

```
Pour chaque chanson :
  1. On combine : Titre + Artiste + Themes + Emotions + Ambiance + Paroles
  2. Ce texte enrichi est envoye a OpenAI Embeddings (text-embedding-3-large)
  3. OpenAI retourne un vecteur de 3072 nombres
  4. FAISS stocke ce vecteur avec les metadonnees (titre, artiste, lien, themes...)
```

### Code explique

```python
# Construction du texte enrichi pour chaque chanson
def build_enriched_text(song, enrichment):
    parts = [
        f"Titre: {song['title']}",
        f"Artiste: {song['artist']}",
    ]

    # On ajoute les themes en FR et EN pour la recherche bilingue
    themes = enrichment.get('themes_fr', []) + enrichment.get('themes_en', [])
    if themes:
        parts.append(f"Themes: {', '.join(themes)}")

    emotions = enrichment.get('emotions_fr', []) + enrichment.get('emotions_en', [])
    if emotions:
        parts.append(f"Emotions: {', '.join(emotions)}")

    parts.append(f"Paroles: {song['lyrics']}")
    return "\n".join(parts)
```

```python
# Le modele d'embedding transforme le texte en vecteurs
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# FAISS stocke les vecteurs avec leurs metadonnees
vectorstore = FAISS.from_texts(texts, embedding=embeddings, metadatas=metadatas)

# Sauvegarde sur disque pour ne pas refaire a chaque lancement
vectorstore.save_local("vector_store")
```

### Qu'est-ce que FAISS ?

**FAISS** = Facebook AI Similarity Search

C'est une bibliotheque creee par Facebook pour chercher rapidement parmi des millions de vecteurs. Elle utilise des algorithmes mathematiques optimises pour calculer la distance entre vecteurs.

Avantage : chercher parmi 1872 vecteurs de 3072 dimensions prend moins d'1 milliseconde.

---

## PARTIE 2 : Application Web (2_app.py)

### But
Serveur web Flask avec un chatbot qui permet de chercher des chansons.

### Architecture de l'application

```
Navigateur (HTML/CSS/JS)
    ↓ requete HTTP POST
Flask (Python)
    ↓ vectorise la requete
OpenAI Embeddings
    ↓ retourne un vecteur
FAISS (comparaison)
    ↓ retourne les chansons les plus proches
Flask → JSON → Navigateur (affichage)
```

### Les 3 modes de recherche

1. **Recherche par paroles** (API `/api/search`)
   - L'utilisateur tape des paroles
   - Le texte est vectorise et compare avec FAISS
   - Les chansons les plus similaires sont retournees

2. **Recherche par theme/emotion** (API `/api/smart`)
   - L'utilisateur tape "chansons sur la liberte"
   - Grace aux enrichissements GPT, les chansons tagguees "liberte" sont trouvees
   - FAISS compare le sens semantique de la requete avec les textes enrichis

3. **Generation de playlist** (API `/api/smart` mode playlist)
   - L'utilisateur tape "playlist festive"
   - Meme principe mais retourne plus de resultats (8 au lieu de 5)
   - Affichage adapte avec un header de playlist

### Code explique (recherche)

```python
@app.route('/api/search', methods=['POST'])
def search():
    # 1. Recuperer la requete de l'utilisateur
    query = data.get('query', '').strip()

    # 2. FAISS vectorise la requete et cherche les plus proches
    #    similarity_search_with_score retourne (Document, distance_L2)
    docs = vectorstore.similarity_search_with_score(query, k=k * 3)

    # 3. Convertir la distance L2 en pourcentage de similarite
    #    Distance petite = haute similarite
    similarity = max(50, min(95, 100 - float(score) * 25))

    # 4. Retourner les resultats en JSON avec metadonnees enrichies
    return jsonify(results)
```

### Detection automatique du type de requete (cote client)

Le JavaScript detecte automatiquement si l'utilisateur cherche par paroles, par theme ou veut une playlist :

```javascript
// Mots-cles qui declenchent le mode playlist
const PLAYLIST_KEYWORDS = ['playlist', 'liste de', 'selection de'];

// Mots-cles qui declenchent la recherche thematique
const THEME_KEYWORDS = ['chanson sur', 'quelque chose de', 'melancolique', 'triste'];

function detectMode(query) {
    if (PLAYLIST_KEYWORDS.some(kw => q.includes(kw))) return 'playlist';
    if (THEME_KEYWORDS.some(kw => q.includes(kw))) return 'smart';
    return 'lyrics';  // Par defaut : recherche par paroles
}
```

---

## Technologies Utilisees

| Technologie | Role | Pourquoi ce choix |
|---|---|---|
| **Python** | Langage principal | Simple, riche en bibliotheques IA |
| **OpenAI Embeddings** (`text-embedding-3-large`) | Transforme le texte en vecteurs de 3072 dimensions | Meilleur modele d'embedding disponible, comprend le francais |
| **GPT-4o-mini** | Enrichissement semantique | Economique (~0.15$ pour 1872 chansons), bon en analyse |
| **FAISS** (Facebook) | Base de donnees vectorielle | Recherche ultra-rapide, meme avec des millions de vecteurs |
| **LangChain** | Framework d'orchestration | Simplifie l'integration OpenAI + FAISS |
| **Flask** | Serveur web Python | Leger, simple, parfait pour une API REST |
| **HTML/CSS/JS** | Interface chatbot | Design moderne inspire de Google, responsive |

---

## Structure des Fichiers

```
Project-AI/
├── .env                    # Cle API OpenAI (NE JAMAIS COMMIT)
├── .gitignore              # Fichiers ignores par Git
├── requirements.txt        # Dependances Python
│
├── french_songs.md         # 1872 chansons (source de donnees)
├── enrichments.json        # Enrichissements GPT (themes, emotions)
│
├── 1b_enrich.py           # PARTIE 1B : Enrichissement GPT
├── 1_vectorize.py          # PARTIE 1  : Vectorisation + FAISS
├── 2_app.py                # PARTIE 2  : Serveur web Flask
│
├── templates/
│   ├── landing.html        # Page d'accueil (presentation)
│   └── chat.html           # Interface chatbot
│
├── vector_store/           # Base FAISS generee (dans .gitignore)
│   ├── index.faiss         # Index des vecteurs
│   ├── index.pkl           # Metadonnees serializees
│   └── metadata.json       # Metadonnees lisibles
│
└── EXPLICATION_RAG.md      # Ce fichier
```

---

## Schema Global du Fonctionnement

```
                        ┌─────────────────────────────────┐
                        │     french_songs.md              │
                        │     (1872 chansons)              │
                        └──────────┬──────────────────────┘
                                   │
                    ┌──────────────┼──────────────┐
                    ↓                             ↓
        ┌───────────────────┐         ┌───────────────────┐
        │   1b_enrich.py    │         │                   │
        │                   │         │                   │
        │   GPT-4o-mini     │         │                   │
        │   analyse chaque  │         │                   │
        │   chanson         │         │                   │
        │        ↓          │         │                   │
        │   enrichments.json│────────>│   1_vectorize.py  │
        │   (themes,        │         │                   │
        │    emotions,      │         │   Texte enrichi   │
        │    ambiance)      │         │        ↓          │
        └───────────────────┘         │   OpenAI Embed.   │
                                      │        ↓          │
                                      │   FAISS stocke    │
                                      │        ↓          │
                                      │   vector_store/   │
                                      └────────┬──────────┘
                                               │
                                               ↓
                                      ┌───────────────────┐
                                      │   2_app.py        │
                                      │                   │
                                      │   Flask (web)     │
                                      │        ↓          │
                                      │   Requete user    │
                                      │   (paroles/theme) │
                                      │        ↓          │
                                      │   Vectorisation   │
                                      │        ↓          │
                                      │   FAISS compare   │
                                      │        ↓          │
                                      │   Resultats +     │
                                      │   themes/emotions │
                                      └───────────────────┘
```

---

## Points Cles a Retenir

1. **RAG = Recherche + IA**
   - On cherche dans une base de donnees vectorielle
   - L'IA comprend le sens, pas juste les mots-cles

2. **Enrichissement GPT = Intelligence supplementaire**
   - GPT-4o-mini analyse chaque chanson pour en extraire themes et emotions
   - Ces infos sont ajoutees au texte avant vectorisation
   - Resultat : la recherche par theme/emotion fonctionne naturellement

3. **Embeddings = Representation numerique du sens**
   - Chaque texte devient un vecteur de 3072 nombres
   - Deux textes similaires ont des vecteurs proches
   - Le modele comprend le francais et l'anglais

4. **FAISS = Recherche ultra-rapide**
   - Compare des milliers de vecteurs instantanement
   - Trouve les plus similaires par distance L2

5. **3 modes de recherche**
   - Par paroles (recherche classique)
   - Par theme/emotion (grace a l'enrichissement GPT)
   - Generation de playlist (mode etendu)

---

## Comment Expliquer au Prof ?

### Version Courte (1 minute) :

"J'ai cree un systeme RAG intelligent pour retrouver des chansons francaises.
D'abord, GPT-4o-mini analyse les 1872 chansons pour en extraire les themes
et emotions. Ensuite, chaque chanson enrichie est vectorisee avec OpenAI
Embeddings et stockee dans FAISS. Quand l'utilisateur tape des paroles,
un theme ou une emotion, sa requete est aussi vectorisee et comparee avec
la base pour trouver les chansons les plus similaires. Le tout est presente
dans un chatbot web moderne."

### Version Detaillee (5 minutes) :

1. **Probleme** : Comment trouver une chanson quand on ne se souvient que de quelques paroles, ou quand on cherche par theme/emotion ?

2. **Solution RAG en 3 etapes** :
   - **Etape 1B** : Enrichissement avec GPT-4o-mini (extraction de themes, emotions, ambiance)
   - **Etape 1** : Vectorisation de chaque chanson enrichie (text-embedding-3-large → 3072 dimensions)
   - **Etape 2** : Recherche par similarite vectorielle (FAISS compare les vecteurs en <1ms)

3. **Innovation** : L'enrichissement GPT permet de chercher par theme ("liberte") ou emotion ("melancolique"), pas seulement par paroles exactes.

4. **Interface** : Un chatbot web conversationnel avec 3 modes (paroles, theme, playlist), affichant scores de similarite, themes et emotions pour chaque resultat.

5. **Technologies** : Python, OpenAI (Embeddings + GPT-4o-mini), FAISS, LangChain, Flask

---

## Avantages de Notre Approche

- **Simple** : 3 fichiers Python + 2 templates HTML
- **Intelligent** : Comprend le sens grace aux embeddings + enrichissement GPT
- **Rapide** : Recherche instantanee grace a FAISS (<1 seconde)
- **Complet** : 3 modes de recherche (paroles, theme, playlist)
- **Professionnel** : Code propre, commente, bien organise
- **Economique** : Enrichissement GPT pour ~0.15$, embeddings pour ~0.50$
- **Moderne** : Interface chatbot responsive avec design Google-like
