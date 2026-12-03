import asyncio
import json

from typing_extensions import TypedDict, Literal

from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama

from agents import agent_documentaire, agent_garantie


# ==================================================
# 1. Etat partagÃ©
# ==================================================

class SAVState(TypedDict, total=False):

    question: str
    image_ref: str
    numero_serie: str

    categorie: str
    agent: str
    reponse: str

    sources: list[str]
    images: list[str]

    next: Literal[
        "agent_documentaire",
        "agent_garantie",
        "FINISH"
    ]


# ==================================================
# 2. ModÃ¨le Ollama
# ==================================================

llm = ChatOllama(
    model="qwen3:4b",
    temperature=0,
    reasoning=False,
    num_predict=30
)


# ==================================================
# 3. Agent orchestrateur
# ==================================================

def orchestrateur(state: SAVState):

    print("\n[Orchestrateur]")

    # Si un agent a dÃ©jÃ  produit une rÃ©ponse
    if state.get("reponse"):

        print("RÃ©ponse disponible : FINISH")

        return {"next": "FINISH"}

    question = state["question"]

    # Classification de la demande
    prompt = f"""
Analyse la question suivante.

Retourne uniquement une catÃ©gorie :

- garantie : garantie, expiration ou numÃ©ro de sÃ©rie.
- documentation : dÃ©pannage, voyant, panne,
  pictogramme ou utilisation d'un appareil.

Question : {question}

RÃ©ponds uniquement par garantie ou documentation.
"""

    response = llm.invoke(prompt)

    categorie = response.content.strip().lower()

    # SÃ©curitÃ© si le modÃ¨le ne respecte pas le format
    if categorie not in ["garantie", "documentation"]:

        if any(
            mot in question.lower()
            for mot in [
                "garantie",
                "numÃ©ro de sÃ©rie",
                "expiration"
            ]
        ):

            categorie = "garantie"

        else:

            categorie = "documentation"

    print("CatÃ©gorie dÃ©tectÃ©e :", categorie)

    if categorie == "garantie":

        print("Orchestrateur -> Agent Garantie")

        return {
            "categorie": "garantie",
            "next": "agent_garantie"
        }

    print("Orchestrateur -> Agent Documentaire")

    return {
        "categorie": "documentation",
        "next": "agent_documentaire"
    }


# ==================================================
# 4. Routage
# ==================================================

def router(state: SAVState):

    return state["next"]


# ==================================================
# 5. Construction du graphe
# ==================================================

builder = StateGraph(SAVState)

builder.add_node(
    "orchestrateur",
    orchestrateur
)

builder.add_node(
    "agent_documentaire",
    agent_documentaire
)

builder.add_node(
    "agent_garantie",
    agent_garantie
)

builder.add_edge(
    START,
    "orchestrateur"
)

builder.add_conditional_edges(
    "orchestrateur",
    router,
    {
        "agent_documentaire": "agent_documentaire",
        "agent_garantie": "agent_garantie",
        "FINISH": END
    }
)

# Les agents rendent la main Ã  l'orchestrateur
builder.add_edge(
    "agent_documentaire",
    "orchestrateur"
)

builder.add_edge(
    "agent_garantie",
    "orchestrateur"
)

graph = builder.compile()


# ==================================================
# 6. Tests
# ==================================================

async def main():

    # Test 1 : Documentation
    print("\n=== SCENARIO 1 : DOCUMENTATION ===")

    resultat1 = await graph.ainvoke(
        {
            "question": (
                "Mon imprimante PX-200 affiche un voyant "
                "clignotant. Que signifie le pictogramme "
                "sur la photo jointe ?"
            ),
            "image_ref": "img_px200_01"
        },
        config={"recursion_limit": 10}
    )

    print(json.dumps(
        resultat1,
        indent=4,
        ensure_ascii=False
    ))

    # Test 2 : Garantie
    print("\n=== SCENARIO 2 : GARANTIE ===")

    resultat2 = await graph.ainvoke(
        {
            "question": (
                "Est-ce que mon imprimante est encore "
                "sous garantie ? Son numÃ©ro de sÃ©rie "
                "est PX200-0042."
            )
        },
        config={"recursion_limit": 10}
    )

    print(json.dumps(
        resultat2,
        indent=4,
        ensure_ascii=False
    ))


if __name__ == "__main__":

    asyncio.run(main())
