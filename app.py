# app.py — Gradio UI for hf-code-education (CPU / Hugging Face Spaces)
# This file must NOT change the validated RAG logic.
# It only calls src/rag_core.py:answer_query(query).
# to launch http://localhost:7860


import os
import sys
import traceback
import gradio as gr
from huggingface_hub import hf_hub_download
import os, shutil


def ensure_faiss_index_present():
    # Dossier attendu par le projet (FAISS local)
    base_dir = "db/faiss_code_edu_by_article"
    os.makedirs(base_dir, exist_ok=True)

    faiss_path = os.path.join(base_dir, "index.faiss")
    pkl_path   = os.path.join(base_dir, "index.pkl")

    # Déjà présent -> on ne retélécharge pas
    if os.path.exists(faiss_path) and os.path.exists(pkl_path):
        return

    # Repo HF qui contient l'index (DATASET, pas model, pas space)
    repo_id = os.getenv("FAISS_REPO_ID", "FabIndy/code-education-faiss-index")

    # Token optionnel (uniquement si repo privé/gated)
    token = os.getenv("HF_TOKEN")
    if not token or not token.startswith("hf_"):
        token = None

    # Téléchargement depuis un dataset repo
    f_faiss = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename="index.faiss",
        token=token,
    )
    f_pkl = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename="index.pkl",
        token=token,
    )

    # Copie vers le chemin local attendu
    shutil.copyfile(f_faiss, faiss_path)
    shutil.copyfile(f_pkl, pkl_path)



ensure_faiss_index_present()



def ensure_model_present():
    os.makedirs("models", exist_ok=True)
    local_path = os.path.join("models", "mistral.gguf")
    if os.path.exists(local_path):
        return

    repo_id = os.environ.get("MODEL_REPO_ID")
    filename = os.environ.get("MODEL_FILENAME", "mistral.gguf")

    if not repo_id:
        raise RuntimeError(
            "Modèle GGUF absent (models/mistral.gguf) et variable MODEL_REPO_ID non définie."
        )

    downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
    import shutil
    shutil.copyfile(downloaded, local_path)

ensure_model_present()



# Ensure we can import src/rag_core.py without requiring src/ to be a package
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Import the validated core
try:
    import rag_core  # src/rag_core.py
except Exception as e:
    raise RuntimeError(
        "Impossible d'importer src/rag_core.py. "
        "Vérifie que le fichier existe bien et qu'il s'appelle exactement rag_core.py."
    ) from e


def _format_result(result) -> str:
    """
    Formats output robustly WITHOUT assuming a strict schema.
    We do NOT modify any RAG logic, just display what comes back.
    """
    if result is None:
        return "Aucune réponse (result=None)."

    # Most common: a string answer
    if isinstance(result, str):
        return result

    # If the core returns a dict-like object
    if isinstance(result, dict):
        # Try common keys while staying generic
        parts = []
        if "mode" in result:
            parts.append(f"Mode: {result['mode']}")
        if "answer" in result:
            parts.append(str(result["answer"]))
        elif "response" in result:
            parts.append(str(result["response"]))
        else:
            # Fallback: dump dict (readable)
            parts.append(str(result))

        # Optional: sources / context / citations
        for k in ["sources", "citations", "articles", "context_used", "context"]:
            if k in result and result[k]:
                parts.append(f"\n\n---\n{k}:\n{result[k]}")
        return "\n\n".join(parts)

    # If the core returns a tuple/list (e.g., (answer, meta))
    if isinstance(result, (tuple, list)):
        return "\n\n".join([str(x) for x in result])

    # Fallback
    return str(result)


def chat_once(user_query: str) -> str:
    """
    Single-shot call to the validated RAG core.
    """
    q = (user_query or "").strip()
    if not q:
        return "Entre une question ou une demande (vide = rien à traiter)."

    try:
        # IMPORTANT: Do not change rag_core logic; just call it.
        result = rag_core.answer_query(q)
        return _format_result(result)
    except Exception:
        # Show error transparently (useful on HF Spaces logs)
        err = traceback.format_exc()
        return "Erreur côté application (pas côté utilisateur):\n\n" + err


CSS = """
/* Police sérieuse, institutionnelle */
:root {
  --font-sans: Inter, "Source Sans 3", Roboto, "Segoe UI", Arial, sans-serif;
}

body, .gradio-container {
  font-family: var(--font-sans) !important;
  font-size: 15px;
  line-height: 1.5;
}

/* Titres plus sobres */
h1, h2, h3 {
  font-weight: 600;
  letter-spacing: -0.01em;
}

/* Page un peu plus compacte */
.gradio-container {
  max-width: 980px !important;
}

/* Réponse : hauteur max + scroll */
#answer textarea {
  max-height: 360px !important;
  overflow-y: auto !important;
  font-size: 14px;
  line-height: 1.55;
}

/* Moins d'espacement vertical */
.wrap {
  gap: 0.6rem !important;
}
"""


with gr.Blocks(
    title="Assistant Code de l’éducation (RAG)",
    css=CSS,
    theme=gr.themes.Soft(),
) as demo:
    gr.Markdown(
        """
# Assistant Code de l’éducation
Cet outil recherche dans le Code de l’éducation (version du 7 janvier 2026) et répond uniquement à partir des articles retrouvés.

### Ce que l’outil fait
- Cite des articles (ou liste des articles pertinents)
- Répond à une question si le texte nécessaire est présent dans les articles retrouvés

### Ce que l’outil ne fait pas
- N’invente pas : si le contexte est insuffisant, il refuse et le dit clairement
- Ne remplace pas une validation juridique

Conseil : pour une citation exacte, demande “Donne l’intégralité de l’article …”.
        """.strip()
    )

    gr.Markdown(
    """
> **Information importante**  
> Lors du premier lancement, l’application peut nécessiter **1 à 2 minutes** d’initialisation.  
> Ensuite, l’utilisation est immédiate.  
> En cas d’utilisation simultanée, les demandes sont traitées **successivement** afin de garantir la fiabilité des réponses.
    """.strip()
)


    with gr.Row():
        inp = gr.Textbox(
            label="Votre demande",
            placeholder="Ex : Donne l’intégralité de l’article D454-14",
            lines=2,
            max_lines=4,
        )

    with gr.Row():
        out = gr.Textbox(
            label="Réponse",
            elem_id="answer",
            lines=10,
            max_lines=14,
        )

    with gr.Row():
        btn = gr.Button("Répondre", variant="primary")
        clear = gr.Button("Effacer")

    btn.click(chat_once, inputs=inp, outputs=out)
    clear.click(lambda: ("", ""), outputs=[inp, out])

    with gr.Accordion("Exemples de requêtes", open=False):
        gr.Examples(
            examples=[
                "Donne l'intégralité de l'article D454-14",
                "Liste les articles qui parlent de l'obligation scolaire",
                "Quelles sont les conditions de nomination d'un chef d'établissement ? Cite uniquement les articles fournis.",
            ],
            inputs=inp,
        )


# HF Spaces expects launch on 0.0.0.0:7860
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
