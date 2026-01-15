#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rag_core.py – Modes :
- LIST     : rapide (FAISS, pas de LLM)
- FULLTEXT : rapide (texte exact depuis JSONL, pas de LLM)
- EXPLAIN  : rapide -> en réalité une SYNTHÈSE extractive (text mining), pas une explication
- QA       : présent, mais accéléré (moins de garde-fous, avertissement utilisateur)

Notes produit :
- EXPLAIN = synthèse (extraits du texte), déterministe -> zéro hallucination
- QA = interprétation/réponse rédigée par LLM (CPU) -> plus lent, à vérifier sur les textes
"""

import json
import os
import re
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from llama_cpp import Llama


# ==================== CONFIG ====================

CHUNKS_PATH = Path("data/chunks_articles.jsonl")
DB_DIR = Path("db/faiss_code_edu_by_article")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SNIPPET_CHARS = 260

# --- EXPLAIN (synthèse extractive) ---
EXTRACT_MAX_SEGMENTS = 5
EXTRACT_MAX_CHARS_TOTAL = 900
EXTRACT_MIN_SEG_LEN = 30
EXTRACT_MAX_SEG_LEN = 420

# --- QA : accélération ---
QA_TOP_K_FINAL = int(os.environ.get("QA_TOP_K_FINAL", "2"))          # 1 ou 2 conseillé sur CPU
QA_DOC_MAX_CHARS = int(os.environ.get("QA_DOC_MAX_CHARS", "700"))   # tronque le contexte envoyé au LLM
QA_MAX_TOKENS = int(os.environ.get("QA_MAX_TOKENS", "140"))         # court
QA_TEMPERATURE = float(os.environ.get("QA_TEMPERATURE", "0.1"))     # stable

ARTICLE_ID_RE = re.compile(
    r"\b(?:article\s+)?([LDR]\s?\d{1,4}(?:[.-]\d+){0,4})\b",
    flags=re.IGNORECASE,
)

# On garde les triggers, mais on va router autrement :
# - EXPLAIN = "Synthèse (extraction)" => nécessite ID article
# - QA accepte aussi les formulations "explique-moi en termes simples..." -> QA
EXPLAIN_TRIGGERS = [
    "synthèse", "synthese", "points clés", "points cles",
    "extraits", "extrait", "résumé extractif", "resume extractif",
]

# On garde aussi "explique/résume" mais attention :
# si la demande contient "explique" + ID et qu'on veut une explication LLM => QA.
# si la demande contient "synthèse" / "points clés" => EXPLAIN.
EXPLAINISH_WORDS = [
    "explique", "expliquer", "explication",
    "résume", "resume", "résumé", "reformule", "simplifie",
    "en termes simples", "vulgarise", "clarifie",
]

LIST_TRIGGERS = [
    "quels articles", "quelles dispositions", "articles parlent",
    "articles qui parlent", "articles sur", "donne les articles",
    "cite les articles", "références", "references",
]

FULLTEXT_TRIGGERS = [
    "contenu exact", "texte exact", "texte intégral", "texte integral",
    "intégral", "integral", "cite intégralement", "cite integralement",
    "donne l'intégralité", "donne l'integralite", "recopie", "reproduis",
    "affiche l'article", "donne l'article", "donne moi l'article",
]

_REFUSAL = "Je ne peux pas répondre avec certitude à partir des articles fournis."

_EXPLAIN_REFUSAL = (
    "Pour produire une synthèse extractive, indique un identifiant d’article (ex : D422-5). "
    "Sinon, commence par : \"Quels articles parlent de … ?\""
)

_QA_WARNING = (
    "Mode QA (interprétation) : la réponse ci-dessous est rédigée par un modèle IA sur CPU. "
    "Elle peut être incomplète ou imprécise. Vérifie toujours sur le texte exact des articles."
)


# ==================== LLM INIT ====================
# n_ctx réduit pour accélérer QA sur CPU.
llm = Llama(
    model_path="models/model.gguf",
    n_ctx=1024,
    n_threads=10,
    n_batch=128,
    verbose=False,
)


def llm_generate_qa(prompt: str) -> str:
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=QA_TEMPERATURE,
        max_tokens=QA_MAX_TOKENS,
    )
    return out["choices"][0]["message"]["content"].strip()


# ==================== UTILS ====================

def normalize_article_id(raw: str) -> str:
    return raw.strip().upper().replace(" ", "").replace(".", "-")


def extract_article_id(q: str) -> Optional[str]:
    m = ARTICLE_ID_RE.search(q or "")
    return normalize_article_id(m.group(1)) if m else None


def safe_snippet(text: str, n: int) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n].rstrip() + "…"


def load_article_text(article_id: str) -> Optional[str]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Fichier chunks introuvable : {CHUNKS_PATH}")

    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            aid = normalize_article_id(obj.get("article_id", ""))
            if aid == article_id:
                return (obj.get("text") or "").strip()
    return None


def is_list_request(q: str) -> bool:
    ql = (q or "").lower()
    return any(t in ql for t in LIST_TRIGGERS)


def is_fulltext_request(q: str) -> bool:
    ql = (q or "").lower()
    return any(t in ql for t in FULLTEXT_TRIGGERS)


def is_explain_synthesis_request(q: str) -> bool:
    """
    EXPLAIN = synthèse extractive si :
    - le texte contient des marqueurs explicites de synthèse/points clés/extraits
    ET
    - un ID d'article est présent
    """
    ql = (q or "").lower()
    return any(t in ql for t in EXPLAIN_TRIGGERS)


# ==================== VECTORSTORE ====================

_VS: Optional[FAISS] = None


def get_vectorstore() -> FAISS:
    global _VS
    if _VS is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        _VS = FAISS.load_local(
            str(DB_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return _VS


# ==================== EXTRACTIVE SUMMARY (FAST) ====================

_NORMATIVE_PATTERNS = [
    r"\bdoit\b", r"\bdoivent\b", r"\best\b", r"\bsont\b",
    r"\bpeut\b", r"\bpeuvent\b",
    r"\best tenu\b", r"\bsont tenus\b", r"\best tenu de\b",
    r"\best interdit\b", r"\bil est interdit\b",
    r"\bobligatoire\b", r"\bobligation\b",
    r"\bsi\b", r"\blorsque\b", r"\bsauf\b", r"\bà condition\b", r"\ba condition\b",
    r"\bdans le cas\b", r"\ben cas\b", r"\btoutefois\b",
    r"\bI\.\b", r"\bII\.\b", r"\bIII\.\b", r"\b1°\b", r"\b2°\b", r"\b3°\b",
]


def _split_into_segments(text: str) -> List[str]:
    if not text:
        return []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    segs: List[str] = []
    for ln in lines:
        if len(ln) > 600:
            parts = re.split(r"(?<=[.;:])\s+", ln)
            segs.extend([p.strip() for p in parts if p.strip()])
        else:
            segs.append(ln)
    return segs


def _score_segment(seg: str) -> int:
    s = 0
    low = seg.lower()
    for pat in _NORMATIVE_PATTERNS:
        if re.search(pat, low, flags=re.IGNORECASE):
            s += 2
    if re.search(r"\b(décret|arrêté|loi|code)\b", low):
        s += 1
    if len(seg) > 450:
        s -= 1
    return s


def extractive_summary(article_id: str, article_text: str) -> str:
    """
    SYNTHÈSE extractive (rapide) :
    - sélection de segments clés (extraction)
    - aucune génération => zéro hallucination
    """
    segs = _split_into_segments(article_text)
    cleaned: List[str] = []
    for s in segs:
        s = " ".join(s.split())
        if len(s) < EXTRACT_MIN_SEG_LEN:
            continue
        if len(s) > EXTRACT_MAX_SEG_LEN:
            s = s[:EXTRACT_MAX_SEG_LEN].rstrip() + "…"
        cleaned.append(s)

    if not cleaned:
        return f"Synthèse impossible : texte vide ou non exploitable.\n\nArticles cités : {article_id}"

    scored = sorted((( _score_segment(s), s) for s in cleaned), key=lambda x: x[0], reverse=True)

    picked = [s for (sc, s) in scored if sc > 0][:EXTRACT_MAX_SEGMENTS]
    if not picked:
        picked = cleaned[:min(EXTRACT_MAX_SEGMENTS, len(cleaned))]

    out_parts = []
    total = 0
    for s in picked:
        if total + len(s) > EXTRACT_MAX_CHARS_TOTAL and out_parts:
            break
        out_parts.append(f"- {s}")
        total += len(s)

    body = (
        "Synthèse (extraits du texte, sans reformulation) :\n"
        + "\n".join(out_parts)
    )
    return f"{body}\n\nArticles cités : {article_id}"


# ==================== QA PROMPT (FAST) ====================

def _truncate(s: str, n: int) -> str:
    if not s:
        return ""
    s = s.strip()
    return s if len(s) <= n else s[:n].rstrip() + "\n[...]\n"


def build_qa_prompt_fast(question: str, context: str, sources: List[str]) -> str:
    """
    Prompt QA volontairement plus léger :
    - on autorise une réponse "interprétative"
    - on demande de rester aligné sur le contexte, sans prétendre à l'exactitude parfaite
    - pas d'obligation de format strict qui pourrait provoquer des refus
    """
    src = ", ".join(sources)
    return f"""Tu es un assistant qui aide à comprendre le Code de l'éducation (France).

CONTRAINTE :
- Appuie-toi en priorité sur le CONTEXTE fourni.
- Si l'information n'est pas dans le contexte, dis-le simplement.
- Réponse courte, pratique, 5-8 phrases max.

QUESTION :
{question}

CONTEXTE :
{context}

Indique à la fin : "Sources (articles) : {src}"
"""


# ==================== CORE ====================

def answer_query(q: str) -> Dict[str, Any]:
    q = (q or "").strip()
    if not q:
        return {"mode": "QA", "answer": _REFUSAL, "articles": []}

    article_id = extract_article_id(q)

    # ---------- FULLTEXT ----------
    if article_id and is_fulltext_request(q):
        text = load_article_text(article_id)
        return {"mode": "FULLTEXT", "answer": text or _REFUSAL, "articles": [article_id]}

    # ---------- LIST ----------
    if is_list_request(q):
        vs = get_vectorstore()
        docs = vs.similarity_search(q, k=5)
        arts = list({normalize_article_id(d.metadata.get("article_id", "")) for d in docs})
        return {"mode": "LIST", "answer": "", "articles": arts}

    # ---------- EXPLAIN (SYNTHÈSE extractive) ----------
    # On déclenche EXPLAIN uniquement si la demande explicite "synthèse/points clés/extraits"
    # + ID article. Sinon, les "explique-moi..." partent en QA (interprétation).
    if is_explain_synthesis_request(q):
        if not article_id:
            return {"mode": "EXPLAIN", "answer": _EXPLAIN_REFUSAL, "articles": []}

        text = load_article_text(article_id)
        if not text:
            return {"mode": "EXPLAIN", "answer": f"Article {article_id} introuvable.", "articles": []}

        summary = extractive_summary(article_id, text)
        return {"mode": "EXPLAIN", "answer": summary, "articles": [article_id]}

    # ---------- QA (FAST) ----------
    # Inclut :
    # - questions ouvertes ("Un chef d'établissement peut-il...")
    # - "explique-moi en termes simples l'article X" => QA (interprétation)
    vs = get_vectorstore()
    docs = vs.similarity_search(q, k=max(1, QA_TOP_K_FINAL))
    sources = [normalize_article_id(d.metadata.get("article_id", "")) for d in docs]

    # Contexte tronqué pour réduire latence CPU
    ctx_parts: List[str] = []
    for d in docs[:max(1, QA_TOP_K_FINAL)]:
        aid = normalize_article_id(d.metadata.get("article_id", "UNKNOWN"))
        txt = _truncate(d.page_content or "", QA_DOC_MAX_CHARS)
        ctx_parts.append(f"[{aid}]\n{txt}")

    context = "\n\n".join(ctx_parts).strip()

    prompt = build_qa_prompt_fast(q, context, sources)
    ans = llm_generate_qa(prompt).strip()

    # On ajoute un avertissement clair au-dessus
    final = f"{_QA_WARNING}\n\n{ans}"

    return {"mode": "QA", "answer": final, "articles": sources}
