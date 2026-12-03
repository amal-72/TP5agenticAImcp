
import json
import math
from pathlib import Path
from functools import lru_cache

from langchain_ollama import ChatOllama, OllamaEmbeddings


# ==================================================
# 1. Chargement des documents
# ==================================================

DATA_DIR = Path(__file__).parent / "data"

with open(
    DATA_DIR / "manuels.json",
    encoding="utf-8"
) as f:
    documents = json.load(f)


# ==================================================
# 2. Modèles
# ==================================================

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://127.0.0.1:11434"
)

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0,
    num_predict=200,
    base_url="http://127.0.0.1:11434"
)


# ==================================================
# 3. Similarité cosinus
# ==================================================

def cosine_similarity(a, b):

    produit = sum(x * y for x, y in zip(a, b))

    norme_a = math.sqrt(sum(x * x for x in a))

    norme_b = math.sqrt(sum(y * y for y in b))

    if norme_a == 0 or norme_b == 0:
        return 0

    return produit / (norme_a * norme_b)


# ==================================================
# 4. Indexation des documents et figures
# ==================================================

@lru_cache(maxsize=1)
def index_documents():

    textes = []

    for doc in documents:

        texte = (
            f"{doc['appareil']} "
            f"{doc['texte']} "
            f"{doc['description_image']}"
        )

        textes.append(texte)

    return embeddings.embed_documents(textes)


# ==================================================
# 5. Recherche documentaire
# ==================================================

def rechercher(question, image_ref=""):

    if image_ref:

        for doc in documents:

            if doc["image_ref"] == image_ref:

                return [doc]

        raise ValueError("Référence image inconnue.")

    vecteurs = index_documents()

    question_vector = embeddings.embed_query(question)

    scores = []

    for doc, vecteur in zip(documents, vecteurs):

        score = cosine_similarity(
            question_vector,
            vecteur
        )

        scores.append((score, doc))

    scores.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return [doc for score, doc in scores[:2]]


# ==================================================
# 6. RAG multimodal
# ==================================================

def rag_multimodal(question: str, image_ref: str = ""):

    resultats = rechercher(question, image_ref)

    contexte = "\n\n".join(
        f"Source : {doc['source']}\n"
        f"Passage : {doc['texte']}\n"
        f"Figure : {doc['description_image']}"
        for doc in resultats
    )

    prompt = f"""
Tu es un assistant du service après-vente (SAV).

Consignes :
- Réponds exclusivement en français.
- Réponds directement à la question.
- Utilise uniquement les informations du contexte.
- Ne montre pas ton raisonnement.
- Ne reformule pas la question.
- Sois précis et concis : deux phrases maximum.
- Si le contexte ne contient pas la réponse, indique-le clairement.

CONTEXTE :
{contexte}

QUESTION :
{question}

RÉPONSE :
"""

    response = llm.invoke(prompt)

    reponse = response.content.strip()

    return {
        "reponse": reponse,
        "sources": [
            doc["source"]
            for doc in resultats
        ],
        "images": [
            doc["image_ref"]
            for doc in resultats
        ]
    }


# ==================================================
# 7. Test
# ==================================================

if __name__ == "__main__":

    resultat = rag_multimodal(
        question=(
            "Mon imprimante PX-200 affiche un voyant "
            "clignotant. Que signifie le pictogramme ?"
        ),
        image_ref="img_px200_01"
    )

    print("\n=== RESULTAT RAG ===\n")

    print(json.dumps(
        resultat,
        indent=4,
        ensure_ascii=False
    ))
