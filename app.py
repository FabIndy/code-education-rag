# app.py — Gradio UI for hf-code-education (CPU / Hugging Face Spaces)
# This file must NOT change the validated RAG logic.
# It only calls src/rag_core.py:answer_query(query).
# HF Spaces expects launch on 0.0.0.0:7860

import os
import sys
import traceback
import shutil
from pathlib import Path

import gradio as gr
from huggingface_hub import hf_hub_download


# ----------------------------
# Assets download (FAISS + GGUF)
# ----------------------------

def ensure_faiss_index_present():
    repo_id = os.environ.get("FAISS_REPO_ID", "FabIndy/code-education-faiss-index")
    token = os.environ.get("HF_TOKEN")  # optional if public dataset

    local_dir = Path("db/faiss_code_edu_by_article")
    local_dir.mkdir(parents=True, exist_ok=True)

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

    shutil.copyfile(f_faiss, local_dir / "index.faiss")
    shutil.copyfile(f_pkl, local_dir / "index.pkl")


def ensure_model_present():
    os.makedirs("models", exist_ok=True)

    # Stable local name expected by rag_core.py
    local_path = os.path.join("models", "model.gguf")
    if os.path.exists(local_path):
        return

    repo_id = os.environ.get("MODEL_REPO_ID")
    filename = os.environ.get("MODEL_FILENAME")

    if not repo_id:
        raise RuntimeError(
            "Modèle GGUF absent (models/model.gguf) et variable MODEL_REPO_ID non définie."
        )
    if not filename:
        raise RuntimeError(
            "Variable MODEL_FILENAME non définie (ex: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)."
        )

    downloaded = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model")
    shutil.copyfile(downloaded, local_path)


ensure_faiss_index_present()
ensure_model_present()


# ----------------------------
# Import validated RAG core (do not modify)
# ----------------------------

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

try:
    import rag_core  # src/rag_core.py
except Exception as e:
    raise RuntimeError(
        "Impossible d'importer src/rag_core.py. "
        "Vérifie que le fichier existe bien et qu'il s'appelle exactement rag_core.py."
    ) from e


# ----------------------------
# Helpers (display only)
# ----------------------------

def _render_list(articles) -> str:
    if not articles:
        return "Aucun article trouvé."
    arts = [str(a).strip() for a in articles if str(a).strip()]
    arts = sorted(set(arts))
    return "Articles proposés :\n" + "\n".join([f"- {a}" for a in arts])


def _format_result(result) -> str:
    """
    Formats output robustly WITHOUT changing RAG logic.
    We keep a minimal/pro feel, but allow debugging via mode.
    """
    if result is None:
        return "Aucune réponse."

    if isinstance(result, str):
        return result.strip() or "Aucune réponse."

    if isinstance(result, dict):
        mode = str(result.get("mode", "")).strip()
        answer = result.get("answer", result.get("response", ""))
        answer = "" if answer is None else str(answer).strip()
        articles = result.get("articles") or []

        # LIST is usually answer="" and only articles
        if mode.upper() == "LIST":
            return _render_list(articles)

        # Other modes => show answer + footer
        footer_parts = []
        if mode:
            footer_parts.append(f"Mode : {mode}")
        if articles:
            footer_parts.append("Articles : " + ", ".join([str(a) for a in articles]))

        footer = ("\n\n—\n" + " | ".join(footer_parts)) if footer_parts else ""
        return (answer if answer else "Aucune réponse.") + footer

    if isinstance(result, (tuple, list)):
        return "\n\n".join([str(x) for x in result])

    return str(result)


def call_core(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return "Entre une demande."
    try:
        result = rag_core.answer_query(q)  # validated logic
        return _format_result(result)
    except Exception:
        return "Erreur côté application :\n\n" + traceback.format_exc()


# ----------------------------
# Tab-specific wrappers (implicit routing without touching rag_core)
# ----------------------------

def tab_list(theme: str) -> str:
    t = (theme or "").strip()
    if not t:
        return "Entre un thème (ex : vacances scolaires, conseil de classe, obligation scolaire)."
    # Force LIST trigger (rag_core will route)
    return call_core(f"Quels articles parlent de {t} ?")


def tab_fulltext(article_id: str) -> str:
    a = (article_id or "").strip()
    if not a:
        return "Entre un identifiant d’article (ex : D422-5, L111-1, R421-10)."
    # Force FULLTEXT trigger
    return call_core(f"Donne l’intégralité de l’article {a}")


def tab_synthese(article_id: str) -> str:
    a = (article_id or "").strip()
    if not a:
        return "Entre un identifiant d’article (ex : D422-5)."
    # Triggers SYNTHESIS routing in rag_core (via explain/synthèse triggers)
    return call_core(f"Synthèse (points clés) de l’article {a}")


def tab_summary_ai(article_id: str) -> str:
    a = (article_id or "").strip()
    if not a:
        return "Entre un identifiant d’article (ex : D422-5)."
    # Triggers SUMMARY_AI routing in rag_core (new)
    return call_core(f"Résumé IA de l’article {a}")


def tab_qa(question: str) -> str:
    q = (question or "").strip()
    if not q:
        return "Entre une question."
    # Free QA (slower, interpretative) – warning is added by rag_core
    return call_core(q)


def clear_all():
    return "", "", "", "", ""


# ----------------------------
# UI
# ----------------------------

CSS = """
:root {
  --font-sans: Inter, "Source Sans 3", Roboto, "Segoe UI", Arial, sans-serif;
}
body, .gradio-container {
  font-family: var(--font-sans) !important;
  font-size: 15px;
  line-height: 1.5;
}
.gradio-container {
  max-width: 980px !important;
}
#answer textarea {
  max-height: 480px !important;
  overflow-y: auto !important;
  font-size: 14px;
  line-height: 1.55;
}
.small-note {
  font-size: 13px;
  opacity: 0.9;
}
"""

THEME = gr.themes.Soft()

with gr.Blocks(title="Code de l’éducation — Assistant (RAG)", css=CSS, theme=THEME) as demo:
    gr.Markdown(
        """
# Code de l’éducation — Assistant (RAG)

Outil de consultation des articles du Code de l’éducation, destiné aux chefs d’établissement.

Méthode recommandée (simple et robuste)
1) **Trouver des articles** (LIST)
2) **Lire le texte officiel** (FULLTEXT)
3) **Résumé** : au choix
   - **Extraits officiels (fiable)** : passages clés copiés du texte (sans reformulation)
   - **Résumé IA** : reformulation pour lecture rapide (peut contenir des erreurs)

> Le mode Question (IA) est interprétatif : à vérifier sur le texte officiel.
        """.strip()
    )

    gr.Markdown(
        """  
> Au premier lancement, l’application peut nécessiter 1 à 2 minutes d’initialisation (téléchargement index et modèle).  
> Ensuite, l’utilisation est immédiate.
        """.strip()
    )

    with gr.Tabs():
        # 1) LIST
        with gr.Tab("Trouver des articles"):
            list_inp = gr.Textbox(
                label="Thème",
                placeholder="Ex : vacances scolaires, conseil de classe, obligation scolaire…",
                lines=1,
            )
            list_btn = gr.Button("Rechercher", variant="primary")
            gr.Markdown(
                "<div class='small-note'>Conseil : commence presque toujours par ici. C’est le plus rapide.</div>"
            )

        # 2) FULLTEXT
        with gr.Tab("Texte officiel"):
            full_inp = gr.Textbox(
                label="Identifiant d’article",
                placeholder="Ex : D422-5",
                lines=1,
            )
            full_btn = gr.Button("Afficher", variant="primary")
            gr.Markdown(
                "<div class='small-note'>Le texte officiel est la référence. À utiliser pour vérifier toute interprétation.</div>"
            )

        # 3) RESUME (SYNTHESIS + SUMMARY_AI)
        with gr.Tab("Résumé"):
            syn_inp = gr.Textbox(
                label="Identifiant d’article",
                placeholder="Ex : D422-5",
                lines=1,
            )

            with gr.Row():
                syn_btn = gr.Button("Extraits officiels (fiable)", variant="primary")
                sum_btn = gr.Button("Résumé IA (peut contenir des erreurs)", variant="secondary")

            gr.Markdown(
                "<div class='small-note'>"
                "<b>Extraits officiels</b> = passages clés copiés du texte officiel (sans reformulation). "
                "<b>Résumé IA</b> = reformulation pour lecture rapide : à vérifier sur le texte officiel."
                "</div>"
            )

    out = gr.Textbox(label="Réponse", elem_id="answer", lines=12, max_lines=20)

    # Advanced QA (collapsed)
    with gr.Accordion("Avancé : Question (IA)", open=False):
        qa_inp = gr.Textbox(
            label="Votre question",
            placeholder="Ex : Un chef d’établissement peut-il organiser un conseil de classe après 19h ?",
            lines=3,
            max_lines=6,
        )
        qa_btn = gr.Button("Poser la question", variant="primary")
        gr.Markdown(
            "<div class='small-note'>Attention : réponse rédigée par IA, risque d’erreur. Toujours vérifier sur le texte officiel.</div>"
        )

    with gr.Row():
        clear = gr.Button("Effacer", variant="secondary")

    # Wire actions
    list_btn.click(tab_list, inputs=list_inp, outputs=out)
    full_btn.click(tab_fulltext, inputs=full_inp, outputs=out)

    syn_btn.click(tab_synthese, inputs=syn_inp, outputs=out)
    sum_btn.click(tab_summary_ai, inputs=syn_inp, outputs=out)

    qa_btn.click(tab_qa, inputs=qa_inp, outputs=out)

    clear.click(
        clear_all,
        outputs=[list_inp, full_inp, syn_inp, qa_inp, out],
    )

    with gr.Accordion("Exemples", open=False):
        gr.Markdown(
            "- **Trouver des articles** : `vacances scolaires`\n"
            "- **Texte officiel** : `D422-5`\n"
            "- **Résumé / Extraits officiels** : `D422-5`\n"
            "- **Résumé / Résumé IA** : `D422-5`\n"
            "- **Question (IA)** : `Un chef d’établissement peut-il organiser un conseil de classe après 19h ?`\n"
        )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
    )
