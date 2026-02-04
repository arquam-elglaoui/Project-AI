
from dotenv import load_dotenv
import os

load_dotenv()  # Charger les variables d'environnement depuis le fichier .env

from langchain_openai import OpenAIEmbeddings

# Initialiser le modèle d'embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# Vectoriser un texte
text = "LangChain permet de construire des applications IA"
vector = embeddings.embed_query(text)

print(f"Dimension du vecteur: {len(vector)}")  # 3072
print(f"Premiers éléments: {vector[:5]}")
# [-0.0085, -0.0334, -0.0089, -0.0036, 0.0105]


# 1. Créez le modèle d'embeddings avec "text-embedding-3-large"
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

# 2. Vectorisez ce texte
text = "Python est un langage de programmation"
vector = embeddings.embed_query(text)

print(f"Vecteur de dimension {len(vector)}")

