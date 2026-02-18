# ♪ Musixmatch — Recherche de Chansons par Paroles

Système RAG qui permet de retrouver le titre d'une chanson en tapant simplement quelques paroles dont on se souvient.

---

## Utilisation

### Étape 1 — Vectoriser les chansons (une seule fois)

```bash
python 1_vectorize.py
```

### Étape 2 — Lancer l'application

```bash
python 2_app.py
```

Ouvrir **http://127.0.0.1:5000** dans le navigateur.

---

## Structure du Projet

```
Musixmatch/
├── 1_vectorize.py       # PARTIE 1 : Vectorisation des chansons
├── 2_app.py             # PARTIE 2 : Serveur web Flask + API de recherche
├── templates/
│   └── index.html       # Interface chatbot (HTML / CSS / JS)
├── french_songs.md      # Fichier source (1872 chansons)
├── vector_store/        # Base vectorielle FAISS (générée)
├── requirements.txt
├── .env                 # Clé API OpenAI
└── EXPLICATION_RAG.md   # Documentation pédagogique
```

---

## Technologies

- **OpenAI Embeddings** — text-embedding-3-large (vectorisation)
- **FAISS** — recherche vectorielle rapide
- **Flask** — serveur web Python
- **HTML / CSS / JS** — interface chatbot
