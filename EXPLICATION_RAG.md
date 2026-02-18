# 📚 Explication du Projet RAG - Recherche de Chansons

## 🎯 Objectif du Projet

Créer un système qui permet de trouver le nom d'une chanson en tapant seulement quelques paroles dont on se souvient.

---

## 🤔 Qu'est-ce que le RAG ?

**RAG = Retrieval-Augmented Generation** (Génération Augmentée par Récupération)

C'est une technique qui combine :
1. **La recherche** dans une base de données
2. **L'intelligence artificielle** pour comprendre et répondre

### Analogie Simple 🏪

Imaginez une bibliothèque géante :
- **Sans RAG** : Vous devez lire tous les livres pour trouver une information
- **Avec RAG** : Vous avez un assistant intelligent qui :
  1. Comprend votre question
  2. Cherche rapidement dans tous les livres
  3. Vous donne les meilleures réponses

---

## 🔄 Comment Fonctionne Notre Projet ?

### **PARTIE 1 : La Vectorisation** (1_vectorize.py)

**Objectif** : Transformer toutes les chansons en "empreintes numériques"

#### Étapes :

1. **Lecture des chansons** 📖
   - On lit le fichier `french_songs.md` qui contient 1872 chansons
   - Chaque chanson a : titre, artiste, paroles

2. **Transformation en vecteurs** 🔢
   - On utilise **OpenAI Embeddings** (un modèle d'IA spécialisé)
   - Chaque chanson devient un vecteur de 3072 nombres
   - Ces nombres représentent le "sens" des paroles
   
   **Exemple** :
   - "Je vole sans fumée" → `[0.12, -0.45, 0.78, ...]` (3072 nombres)
   - "Mes chers parents je pars" → `[0.34, -0.23, 0.56, ...]` (3072 nombres)

3. **Stockage dans FAISS** 💾
   - FAISS est une base de données spécialisée pour les vecteurs
   - On sauvegarde tous les vecteurs avec leurs métadonnées (titre, artiste)
   - C'est comme une bibliothèque indexée ultra-rapide

**Résultat** : Un fichier `vector_store/` contenant toutes les chansons vectorisées

---

### **PARTIE 2 : La Recherche** (2_app.py)

**Objectif** : Trouver des chansons à partir de paroles

#### Étapes :

1. **L'utilisateur tape des paroles** ⌨️
   - Exemple : "Je vole sans fumée"

2. **Transformation de la requête** 🔄
   - Les paroles tapées sont aussi transformées en vecteur
   - Même modèle que pour la vectorisation

3. **Recherche de similarité** 🔍
   - On compare le vecteur de la requête avec TOUS les vecteurs stockés
   - FAISS calcule la "distance" entre les vecteurs
   - Plus la distance est petite, plus les chansons sont similaires

4. **Affichage des résultats** 📊
   - Les chansons les plus proches sont affichées
   - Avec titre, artiste, score de similarité

**Résultat** : L'utilisateur trouve sa chanson ! 🎉

---

## 🎨 Pourquoi C'est Intelligent ?

### Avantages du RAG :

1. **Compréhension du sens** 🧠
   - Pas juste une recherche de mots-clés
   - Comprend le sens des paroles
   - "Je vole" et "Je m'envole" sont reconnus comme similaires

2. **Recherche rapide** ⚡
   - FAISS permet de chercher parmi des milliers de chansons en millisecondes
   - Même avec 1872 chansons, c'est instantané

3. **Robuste aux erreurs** ✅
   - Même si vous oubliez des mots ou faites des fautes
   - Le système trouve quand même la chanson

---

## 📊 Schéma du Fonctionnement

```
┌─────────────────────────────────────────────────┐
│  PARTIE 1 : VECTORISATION                      │
├─────────────────────────────────────────────────┤
│                                                 │
│  french_songs.md  →  Parser  →  1872 chansons  │
│                                                 │
│  1872 chansons  →  OpenAI Embeddings  →        │
│                                                 │
│  1872 vecteurs (3072 dimensions chacun)        │
│                                                 │
│  →  Stockage dans FAISS  →  vector_store/      │
│                                                 │
└─────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────┐
│  PARTIE 2 : RECHERCHE                          │
├─────────────────────────────────────────────────┤
│                                                 │
│  Utilisateur tape: "Je vole sans fumée"        │
│                                                 │
│  →  Transformation en vecteur                  │
│                                                 │
│  →  Comparaison avec tous les vecteurs FAISS    │
│                                                 │
│  →  Calcul des distances (similarité)            │
│                                                 │
│  →  Affichage des 5 meilleures correspondances  │
│                                                 │
└─────────────────────────────────────────────────┘
```

---

## 🛠️ Technologies Utilisées

| Technologie | Rôle | Pourquoi |
|------------|------|----------|
| **OpenAI Embeddings** | Transforme le texte en vecteurs | Comprend le sens des mots |
| **FAISS** | Base de données vectorielle | Recherche ultra-rapide |
| **Streamlit** | Interface web | Facile à utiliser et belle |
| **Python** | Langage de programmation | Simple et puissant |

---

## 💡 Points Clés à Retenir

1. **RAG = Recherche + IA**
   - On cherche dans une base de données
   - L'IA comprend le sens, pas juste les mots

2. **Vectorisation = Transformation en nombres**
   - Chaque texte devient un vecteur de nombres
   - Les textes similaires ont des vecteurs proches

3. **FAISS = Moteur de recherche rapide**
   - Compare des milliers de vecteurs instantanément
   - Trouve les plus similaires

4. **Notre projet = 2 parties simples**
   - **Partie 1** : Préparer les données (vectorisation)
   - **Partie 2** : Utiliser les données (recherche)

---

## 🎓 Comment Expliquer au Prof ?

### Version Courte (1 minute) :

"J'ai créé un système RAG qui permet de trouver des chansons par leurs paroles. 
D'abord, j'ai vectorisé 1872 chansons avec OpenAI Embeddings et les ai stockées 
dans FAISS. Ensuite, j'ai créé une interface web où l'utilisateur tape des paroles, 
qui sont aussi vectorisées et comparées avec la base pour trouver les chansons 
les plus similaires."

### Version Détaillée (5 minutes) :

1. **Problème** : Comment trouver une chanson quand on ne se souvient que de quelques paroles ?

2. **Solution RAG** :
   - **Étape 1** : Vectorisation de toutes les chansons (transformation en vecteurs numériques)
   - **Étape 2** : Stockage dans FAISS (base de données vectorielle)
   - **Étape 3** : Recherche par similarité (comparaison des vecteurs)

3. **Résultat** : Un système qui comprend le sens des paroles et trouve rapidement les chansons correspondantes

---

## ✅ Avantages de Notre Approche

- ✅ **Simple** : Seulement 2 fichiers Python
- ✅ **Efficace** : Recherche instantanée parmi 1872 chansons
- ✅ **Intelligent** : Comprend le sens, pas juste les mots
- ✅ **Professionnel** : Code propre et bien organisé
- ✅ **Utilisable** : Interface web moderne et intuitive
