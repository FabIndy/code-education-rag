#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rag_core.py – version corrigée EXPLAIN
"""

import json
import re
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Iterable, Any

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from llama_cpp import Llama


# ==================== CONFIG ====================

CHUNKS_PATH = Path("data/chunks_articles.jsonl")
DB_DIR = Path("db/faiss_code_edu_by_article")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K_FETCH = 30
TOP_K_FINAL = 3
SCORE_THRESHOLD = 1.10

MAX_CHARS_PER_DOC = 1200
SNIPPET_CHARS = 260

ARTICLE_ID_RE = re.compile(
    r"\b(?:article\s+)?([LDR]\s?\d{1,4}(?:[.-]\d+){0,4})\b",
    flags=re.IGNORECASE
)

EXPLAIN_TRIGGERS = [
    "explique", "explication", "résume", "resume",
    "simplifie", "en termes simples", "vulgarise"
]

LIST_TRIGGERS = [
    "quels articles", "articles qui", "articles sur", "références"
]

FULLTEXT_TRIGGERS = [
    "texte exact", "texte intégral", "donne l'article", "intégralité"
]

_REFUSAL = "Je ne peux pas répondre avec certitude à partir des articles fournis."
_EXPLAIN_REFUSAL = (
    "Pour expliquer un article, indique explicitement son identifiant "
    "(ex : D422-5)."
)


# ==================== LLM INIT ====================

llm = Llama(
    model_path="models/model.gguf",
    n_ctx=2048,
    n_threads=10,
    n_batch=128,
    verbose=False,
)


def llm_generate_qa(prompt: str) -> str:
    """Réponse courte, stricte"""
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=120,
    )
    return out["choices"][0]["message"]["content"].strip()


def llm_generate_explain(prompt: str) -> str:
    """Réponse explicative (plus longue)"""
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500,
    )
    return out["choices"][0]["message"]["content"].strip()


# ==================== UTILS ====================

def normalize_article_id(raw: str) -> str:
    return raw.strip().upper().replace(" ", "").replace(".", "-")


def extract_article_id(q: str) -> Optional[str]:
    m = ARTICLE_ID_RE.search(q)
    return normalize_article_id(m.group(1)) if m else None


def is_explain_request(q: str) -> bool:
    ql = q.lower()
    return any(t in ql for t in EXPLAIN_TRIGGERS)


def is_list_request(q: str) -> bool:
    ql = q.lower()
    return any(t in ql for t in LIST_TRIGGERS)


def is_fulltext_request(q: str) -> bool:
    ql = q.lower()
    return any(t in ql for t in FULLTEXT_TRIGGERS)


def load_article_text(article_id: str) -> Optional[str]:
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if normalize_article_id(obj.get("article_id", "")) == article_id:
                return obj.get("text", "").strip()
    return None


# ==================== VECTORSTORE ====================

_VS: Optional[FAISS] = None


def get_vectorstore() -> FAISS:
    global _VS
    if _VS is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        _VS = FAISS.load_local(
            str(DB_DIR),
            embeddings,
            allow_dangerous_deserialization=True
        )
    return _VS


# ==================== PROMPTS ====================

def build_explain_prompt(article_id: str, article_text: str, level: str) -> str:
    return f"""
Tu es un assistant pédagogique spécialisé dans le Code de l'éducation.

ARTICLE :
[{article_id}]
{article_text}

TÂCHE :
Explique cet article de façon {level}, fidèle au texte, sans rien inventer.

INTERDICTIONS :
- Pas d'ajout juridique
- Pas de généralisation
- Pas de suppositions

FORMAT :
- Explication structurée
- Ton clair et accessible
- Aucune citation d'autres articles
"""


def build_qa_prompt(question: str, context: str, allowed: List[str]) -> str:
    return f"""
Tu es un assistant juridique spécialisé dans le Code de l'éducation.

RÈGLES STRICTES :
- Tu réponds uniquement à partir du contexte
- Tu cites uniquement : {", ".join(allowed)}
- Sinon tu refuses

QUESTION :
{question}

CONTEXTE :
{context}

FORMAT FINAL :
Réponse courte.
Dernière ligne : Articles cités : A, B
"""


# ==================== CORE ====================

def answer_query(q: str) -> Dict[str, Any]:
    q = q.strip()
    if not q:
        return {"mode": "QA", "answer": _REFUSAL, "articles": []}

    article_id = extract_article_id(q)

    # ---------- EXPLAIN ----------
    if is_explain_request(q):
        if not article_id:
            return {
                "mode": "EXPLAIN",
                "answer": _EXPLAIN_REFUSAL,
                "articles": []
            }

        text = load_article_text(article_id)
        if not text:
            return {
                "mode": "EXPLAIN",
                "answer": f"Article {article_id} introuvable.",
                "articles": []
            }

        prompt = build_explain_prompt(article_id, text, "simple")
        answer = llm_generate_explain(prompt)

        return {
            "mode": "EXPLAIN",
            "answer": answer,
            "articles": [article_id]
        }

    # ---------- FULLTEXT ----------
    if article_id and is_fulltext_request(q):
        text = load_article_text(article_id)
        return {
            "mode": "FULLTEXT",
            "answer": text or _REFUSAL,
            "articles": [article_id]
        }

    # ---------- LIST ----------
    if is_list_request(q):
        vs = get_vectorstore()
        docs = vs.similarity_search(q, k=5)
        arts = list({normalize_article_id(d.metadata["article_id"]) for d in docs})
        return {
            "mode": "LIST",
            "answer": "",
            "articles": arts
        }

    # ---------- QA ----------
    vs = get_vectorstore()
    docs = vs.similarity_search(q, k=TOP_K_FINAL)
    context = "\n\n".join(d.page_content for d in docs)
    articles = [normalize_article_id(d.metadata["article_id"]) for d in docs]

    prompt = build_qa_prompt(q, context, articles)
    answer = llm_generate_qa(prompt)

    return {
        "mode": "QA",
        "answer": answer,
        "articles": articles
    }
