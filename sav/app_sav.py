import asyncio
from pathlib import Path

import streamlit as st
from PIL import Image

from orchestrateur import graph
from vision import rechercher_image


# ==================================================
# 1. Configuration
# ==================================================

st.set_page_config(
    page_title="Smart SAV AI",
    page_icon="ðŸ› ï¸",
    layout="wide"
)

IMAGE_DIR = Path(__file__).parent / "data" / "images"

st.title("ðŸ› ï¸ Smart SAV AI")

st.caption(
    "Assistant intelligent de service aprÃ¨s-vente "
    "avec LangGraph, MCP, CLIP et Ollama"
)


# ==================================================
# 2. Barre latÃ©rale
# ==================================================

with st.sidebar:

    st.header("Configuration")

    st.success("LLM : Qwen3:4b")
    st.success("Vision : CLIP")
    st.info("Orchestrateur : LangGraph")
    st.info("Protocole : MCP")

    st.divider()

    st.header("Agents disponibles")

    st.write("ðŸ“š Agent documentaire")
    st.write("ðŸ›¡ï¸ Agent garantie")

    st.divider()

    if st.button("Nouvelle demande"):

        st.session_state.pop("resultat", None)
        st.session_state["reset_id"] = (
            st.session_state.get("reset_id", 0) + 1
        )

        st.rerun()


reset_id = st.session_state.get("reset_id", 0)


# ==================================================
# 3. Saisie utilisateur
# ==================================================

st.subheader("Votre demande")

question = st.text_area(
    "DÃ©crivez votre problÃ¨me",
    placeholder="Mon imprimante PX-200 affiche un voyant...",
    key=f"question_{reset_id}"
)

numero_serie = st.text_input(
    "NumÃ©ro de sÃ©rie (facultatif)",
    placeholder="PX200-0042",
    key=f"serie_{reset_id}"
)

photo = st.file_uploader(
    "Importer une photo du pictogramme (facultatif)",
    type=["png", "jpg", "jpeg"],
    key=f"photo_{reset_id}"
)

image_client = None

if photo is not None:

    image_client = Image.open(photo).convert("RGB")

    st.image(
        image_client,
        caption="Photo importÃ©e",
        width=250
    )


# ==================================================
# 4. Traitement de la demande
# ==================================================

if st.button(
    "Analyser ma demande",
    type="primary"
):

    st.session_state.pop("resultat", None)

    if not question.strip():

        st.warning("Veuillez saisir une question.")

    else:

        try:

            image_ref = ""

            with st.spinner("Analyse de votre demande..."):

                # Recherche visuelle CLIP
                if image_client is not None:

                    resultats_images = rechercher_image(
                        image_client
                    )

                    meilleur = resultats_images[0]

                    image_ref = meilleur["image_ref"]

                    st.session_state["vision_result"] = meilleur

                else:

                    st.session_state.pop(
                        "vision_result",
                        None
                    )

                # Appel de l'orchestrateur
                resultat = asyncio.run(
                    graph.ainvoke(
                        {
                            "question": question,
                            "image_ref": image_ref,
                            "numero_serie": numero_serie
                        },
                        config={"recursion_limit": 10}
                    )
                )

                st.session_state["resultat"] = resultat

        except Exception as e:

            st.error(f"Erreur : {e}")


# ==================================================
# 5. Affichage des rÃ©sultats
# ==================================================

if "resultat" in st.session_state:

    resultat = st.session_state["resultat"]

    st.divider()

    st.subheader("RÃ©sultat de l'analyse")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "CatÃ©gorie dÃ©tectÃ©e",
            resultat["categorie"]
        )

    with col2:

        st.metric(
            "Agent sÃ©lectionnÃ©",
            resultat["agent"]
        )

    if "vision_result" in st.session_state:

        vision = st.session_state["vision_result"]

        st.info(
            f"Image la plus similaire : {vision['image_ref']} "
            f"| Score CLIP : {vision['score']:.4f}"
        )

    st.subheader("ðŸ’¬ RÃ©ponse du SAV")

    st.success(resultat["reponse"])

    st.subheader("ðŸ“š Sources")

    for source in resultat.get("sources", []):

        st.write(f"- {source}")

    if resultat.get("images"):

        st.subheader("Figures documentaires")

        for image_ref in resultat["images"]:

            path = IMAGE_DIR / f"{image_ref}.png"

            if path.exists():

                st.image(
                    str(path),
                    caption=image_ref,
                    width=250
                )

    with st.expander("DÃ©tails techniques du workflow"):

        st.json(resultat)

    st.caption(
        "DÃ©monstration pÃ©dagogique utilisant "
        "des donnÃ©es et manuels fictifs."
    )
