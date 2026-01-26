
# src/rag_core.py
from __future__ import annotations

from typing import Dict, Any, List
import json

from src import list as list_mode
from src import fulltext as fulltext_mode
from src import synthesis as synthesis_mode
from src import qa as qa_mode

from src.config import (
    CHUNKS_PATH,
    LIST_TRIGGERS,
    REFUSAL,
    SYNTHESIS_REFUSAL,
    QA_WARNING,
    QA_TOP_K_FINAL,
    QA_DOC_MAX_CHARS,
    QA_MAX_TOKENS,
    QA_TEMPERATURE,
)
from src.utils import (
    normalize_article_id,
    extract_article_id,
    is_list_request,
    is_fulltext_request,
    is_synthesis_request,
)

from src.resources import get_vectorstore, get_llm


# ====================
# MODE SUMMARY_AI (temporaire dans rag_core)
# ====================

# Triggers locaux (on les déplacera ensuite dans config.py + utils.py)
SUMMARY_TRIGGERS = [
    "résumé ia", "resume ia",
    "résumé", "resume",
    "résumer", "resumer",
    "summary",
]

SUMMARY_WARNING = (
    "Résumé IA : reformulation automatique (peut contenir des erreurs ou omissions). "
    "Vérifie toujours sur le texte officiel."
)

# Réglages simples (on les déplacera ensuite dans config.py)
SUMMARY_DOC_MAX_CHARS = 600
SUMMARY_MAX_TOKENS = 80
SUMMARY_TEMPERATURE = 0.1


def is_summary_request(q: str) -> bool:
    ql = (q or "").lower()
    return any(t in ql for t in SUMMARY_TRIGGERS)


def build_summary_prompt(article_id: str, article_text: str) -> str:
    # Prompt minimal, robuste, orienté "zéro invention"
    return f"""Tu aides un professionnel à lire rapidement un article du Code de l'éducation (France).

TÂCHE : produire un résumé fidèle et utile, sans inventer.
RÈGLES :
- Ne cite QUE ce qui est présent dans le texte.
- Pas d’ajout d’information extérieure.
- 4 puces maximum, 1 ligne par puce, 60 mots maximum au total.
- Style neutre, factuel.
- Si le texte est très court, reformule simplement l’idée centrale en 2 à 4 puces.

ARTICLE {article_id} (texte officiel) :
{article_text}
"""


# ====================
# CHARGEMENT CORPUS (UNE FOIS)
# ====================

_ARTICLES: Dict[str, str] | None = None


def get_all_articles() -> Dict[str, str]:
    global _ARTICLES
    if _ARTICLES is None:
        articles: Dict[str, str] = {}
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                aid = normalize_article_id(obj.get("article_id", ""))
                text = obj.get("text") or obj.get("page_content") or ""
                if aid and text:
                    articles[aid] = text
        _ARTICLES = articles
    return _ARTICLES


# ====================
# FULLTEXT
# ====================

def load_article_text(article_id: str) -> str | None:
    return fulltext_mode.load_article_text(
        normalize_article_id(article_id),
        CHUNKS_PATH,
    )


# ====================
# QA
# ====================

def _qa_answer(question: str) -> Dict[str, Any]:
    vs = get_vectorstore()
    docs = vs.similarity_search(question, k=max(1, QA_TOP_K_FINAL))

    sources: List[str] = []
    for d in docs:
        aid = normalize_article_id(d.metadata.get("article_id", ""))
        if aid and aid not in sources:
            sources.append(aid)

    ctx_parts: List[str] = []
    for d in docs[:max(1, QA_TOP_K_FINAL)]:
        aid = normalize_article_id(d.metadata.get("article_id", "UNKNOWN"))
        txt = qa_mode.truncate_text(d.page_content or "", QA_DOC_MAX_CHARS)
        ctx_parts.append(f"[{aid}]\n{txt}")

    prompt = qa_mode.build_qa_prompt_fast(question, "\n\n".join(ctx_parts), sources)

    cfg = qa_mode.QAConfig(
        qa_top_k_final=QA_TOP_K_FINAL,
        qa_doc_max_chars=QA_DOC_MAX_CHARS,
        qa_max_tokens=QA_MAX_TOKENS,
        qa_temperature=QA_TEMPERATURE,
    )

    ans = qa_mode.llm_generate_qa(get_llm(), prompt, cfg=cfg).strip()
    return {
        "mode": "QA",
        "answer": f"{QA_WARNING}\n\n{ans}",
        "articles": sources,
    }


# ====================
# SUMMARY_AI
# ====================

def _summary_ai(article_id: str) -> Dict[str, Any]:
    article_id = normalize_article_id(article_id)
    text = load_article_text(article_id)

    if not text:
        return {
            "mode": "SUMMARY_AI",
            "answer": f"Article {article_id} introuvable.",
            "articles": [],
        }

    short_text = qa_mode.truncate_text(text, SUMMARY_DOC_MAX_CHARS)
    prompt = build_summary_prompt(article_id, short_text)

    # On réutilise le moteur LLM existant sans toucher à qa.py
    cfg = qa_mode.QAConfig(
        qa_top_k_final=1,  # non utilisé ici mais requis par la dataclass
        qa_doc_max_chars=SUMMARY_DOC_MAX_CHARS,
        qa_max_tokens=SUMMARY_MAX_TOKENS,
        qa_temperature=SUMMARY_TEMPERATURE,
    )

    ans = qa_mode.llm_generate_qa(get_llm(), prompt, cfg=cfg).strip()
    return {
        "mode": "SUMMARY_AI",
        "answer": f"{SUMMARY_WARNING}\n\n{ans}",
        "articles": [article_id],
    }


# ====================
# ROUTEUR
# ====================

def answer_query(q: str) -> Dict[str, Any]:
    q = (q or "").strip()
    if not q:
        return {"mode": "QA", "answer": REFUSAL, "articles": []}

    article_id = extract_article_id(q)

    # FULLTEXT
    if article_id and is_fulltext_request(q):
        article_id = normalize_article_id(article_id)
        text = load_article_text(article_id)
        return {
            "mode": "FULLTEXT",
            "answer": text or REFUSAL,
            "articles": [article_id],
        }

    # SUMMARY_AI (doit passer AVANT les fallbacks LIST)
    if article_id and is_summary_request(q):
        return _summary_ai(article_id)

    # LIST (LEXICAL-FIRST) — IMPORTANT : ne charge pas FAISS ici
    if is_list_request(q):
        return list_mode.list_articles(
            q,
            articles=get_all_articles(),
            vs=None,  # <-- crucial pour HF: pas de chargement FAISS inutile
            normalize_article_id=normalize_article_id,
            list_triggers=LIST_TRIGGERS,
            cfg=list_mode.ListConfig(),
        )

    # SYNTHESIS
    if is_synthesis_request(q):
        if not article_id:
            return {"mode": "SYNTHESIS", "answer": SYNTHESIS_REFUSAL, "articles": []}

        article_id = normalize_article_id(article_id)
        text = load_article_text(article_id)
        if not text:
            return {
                "mode": "SYNTHESIS",
                "answer": f"Article {article_id} introuvable.",
                "articles": [],
            }

        return {
            "mode": "SYNTHESIS",
            "answer": synthesis_mode.extractive_summary(article_id, text),
            "articles": [article_id],
        }

    # LIST par défaut si requête courte (nominale) — ne charge pas FAISS ici non plus
    if len(q.split()) <= 5:
        return list_mode.list_articles(
            q,
            articles=get_all_articles(),
            vs=None,  # <-- crucial pour HF
            normalize_article_id=normalize_article_id,
            list_triggers=LIST_TRIGGERS,
            cfg=list_mode.ListConfig(),
        )

    # QA
    return _qa_answer(q)
