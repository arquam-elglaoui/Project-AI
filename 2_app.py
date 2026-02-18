"""
PARTIE 2 : APPLICATION WEB MUSIXMATCH
======================================
Serveur Flask qui :
  1. Charge la base vectorielle FAISS au démarrage
  2. Page d'accueil de présentation (/)
  3. Chatbot de recherche (/chat)
  4. API de recherche (/api/search)
"""

import json
import traceback
from pathlib import Path
from flask import Flask, render_template, jsonify, request as flask_request
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

app = Flask(__name__)

# ── Chargement de la base vectorielle (une seule fois au démarrage) ──────────
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vectorstore = FAISS.load_local(
    "vector_store",
    embeddings=embeddings,
    allow_dangerous_deserialization=True
)

metadata_path = Path("vector_store/metadata.json")
song_count = 0
if metadata_path.exists():
    with open(metadata_path, 'r', encoding='utf-8') as f:
        song_count = len(json.load(f))


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def landing():
    return render_template('landing.html', song_count=song_count)

@app.route('/chat')
def chat():
    return render_template('chat.html', song_count=song_count)

@app.route('/api/search', methods=['POST'])
def search():
    try:
        data = flask_request.get_json(force=True)
        query = data.get('query', '').strip()
        k = int(data.get('k', 5))

        if not query:
            return jsonify([])

        docs = vectorstore.similarity_search_with_score(query, k=k * 3)

        results = []
        seen = set()

        for doc, score in docs:
            title = doc.metadata.get('title', 'Inconnu')
            if title in seen:
                continue
            seen.add(title)

            similarity = max(50, min(95, 100 - float(score) * 25))

            results.append({
                'title': str(title),
                'artist': str(doc.metadata.get('artist', 'Inconnu')),
                'link': str(doc.metadata.get('link', '')),
                'similarity': round(float(similarity), 1),
                'excerpt': str(doc.page_content[:300])
            })

            if len(results) >= k:
                break

        return jsonify(results)

    except Exception:
        return jsonify({'error': traceback.format_exc()}), 500


if __name__ == '__main__':
    print(f"Musixmatch pret! {song_count} chansons indexees")
    print("Ouvrez http://127.0.0.1:8000 dans votre navigateur")
    app.run(host='127.0.0.1', port=8000, use_reloader=False)
