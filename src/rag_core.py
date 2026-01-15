#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rag_core.py – Modes :
- LIST     : rapide (FAISS, pas de LLM) — corrigé : score + seuil + garde lexical + refus si non pertinent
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

# --- LIST (FIABILITÉ) ---
# On récupère large puis on filtre : score + lexical + dédup
LIST_K = int(os.environ.get("LIST_K", "30"))
LIST_MAX_ARTICLES = int(os.environ.get("LIST_MAX_ARTICLES", "8"))
# NOTE: Avec FAISS LangChain, le "score" est généralement une distance (plus petit = meilleur).
# À ajuster sur ton corpus. 0.45–0.75 sont des valeurs usuelles selon l’index.
LIST_SCORE_THRESHOLD = float(os.environ.get("LIST_SCORE_THRESHOLD", "0.60"))
# Garde lexical : au moins 1 mot-clé significatif doit apparaître dans le doc
LIST_REQUIRE_LEXICAL_MATCH = os.environ.get("LIST_REQUIRE_LEXICAL_MATCH", "1") == "1"
LIST_MIN_KEYWORDS = int(os.environ.get("LIST_MIN_KEYWORDS", "1"))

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

# --- Triggers ---
EXPLAIN_TRIGGERS = [
    "synthèse", "synthese", "points clés", "points cles",
    "extraits", "extrait", "résumé extractif", "resume extractif",
]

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
    EXPLAIN = synthèse extractive si le texte contient des marqueurs explicites de synthèse.
    (Un ID d'article sera exigé dans le routing.)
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


# ==================== LIST: KEYWORDS GUARD (FAST) ====================

_STOPWORDS_FR = {
    "de", "des", "du", "la", "le", "les", "un", "une", "et", "ou", "a", "à",
    "au", "aux", "dans", "sur", "pour", "par", "avec", "sans", "ce", "cet",
    "cette", "ces", "qui", "que", "quoi", "dont", "est", "sont", "être",
    "peut", "peuvent", "doit", "doivent", "article", "articles",
    "code", "education", "éducation", "l'", "d'", "du", "des"
}


def _extract_keywords_for_list(q: str) -> List[str]:
    """
    Extraction très simple de mots-clés (sans NLP lourd) :
    - on retire les triggers usuels de LIST
    - on garde des tokens alpha-num >= 3
    - on retire stopwords
    """
    ql = (q or "").lower()

    # enlever quelques formulations fréquentes
    for t in LIST_TRIGGERS:
        ql = ql.replace(t, " ")

    # tokens (lettres + chiffres + -)
    toks = re.findall(r"[a-z0-9àâäçéèêëîïôöùûüÿ\-]{3,}", ql, flags=re.IGNORECASE)
    toks = [t.strip("-") for t in toks if t.strip("-")]

    # filtre stopwords
    out = []
    for t in toks:
        if t in _STOPWORDS_FR:
            continue
        if len(t) < 3:
            continue
        out.append(t)

    # dédup en conservant l’ordre
    seen = set()
    uniq = []
    for t in out:
        if t in seen:
            continue
        seen.add(t)
        uniq.append(t)
    return uniq


def _lexical_match(doc_text: str, keywords: List[str]) -> bool:
    if not keywords:
        return False
    low = (doc_text or "").lower()
    hits = 0
    for kw in keywords:
        if kw in low:
            hits += 1
            if hits >= LIST_MIN_KEYWORDS:
                return True
    return False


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

    # ---------- LIST (CORRIGÉ) ----------
    if is_list_request(q):
        vs = get_vectorstore()

        # Keywords pour garde lexical (très rapide)
        keywords = _extract_keywords_for_list(q)

        # Petit enrichissement "léger" pour stabiliser les embeddings
        # (souvent utile sur corpus juridique)
        list_query = f"articles sur {q}"

        # Récupération large + score (distance FAISS)
        scored_docs: List[Tuple[Any, float]] = vs.similarity_search_with_score(list_query, k=LIST_K)

        kept: List[Tuple[str, float]] = []
        for d, score in scored_docs:
            aid = normalize_article_id(d.metadata.get("article_id", ""))
            if not aid:
                continue

            # Filtre score : on garde seulement si c'est suffisamment proche
            if score > LIST_SCORE_THRESHOLD:
                continue

            # Filtre lexical : au moins 1 mot clé doit apparaître dans le contenu
            if LIST_REQUIRE_LEXICAL_MATCH and keywords:
                if not _lexical_match(d.page_content or "", keywords):
                    continue

            kept.append((aid, score))

        # Tri par score croissant (meilleur d'abord) + dédup
        kept_sorted = sorted(kept, key=lambda x: x[1])
        seen = set()
        articles: List[str] = []
        for aid, _ in kept_sorted:
            if aid in seen:
                continue
            seen.add(aid)
            articles.append(aid)
            if len(articles) >= LIST_MAX_ARTICLES:
                break

        if not articles:
            msg = (
                "Je n’ai pas trouvé d’articles suffisamment pertinents pour ce thème.\n"
                "Conseil : précise ta demande (ex : « conseil de classe composition », "
                "« conseil de classe horaires », « conseil de classe bulletin ») "
                "ou utilise « Texte exact » si tu connais déjà l’article."
            )
            return {"mode": "LIST", "answer": msg, "articles": []}

        return {"mode": "LIST", "answer": "", "articles": articles}

    # ---------- EXPLAIN (SYNTHÈSE extractive) ----------
    if is_explain_synthesis_request(q):
        if not article_id:
            return {"mode": "EXPLAIN", "answer": _EXPLAIN_REFUSAL, "articles": []}

        text = load_article_text(article_id)
        if not text:
            return {"mode": "EXPLAIN", "answer": f"Article {article_id} introuvable.", "articles": []}

        summary = extractive_summary(article_id, text)
        return {"mode": "EXPLAIN", "answer": summary, "articles": [article_id]}

    # ---------- QA (FAST) ----------
    vs = get_vectorstore()
    docs = vs.similarity_search(q, k=max(1, QA_TOP_K_FINAL))
    sources = [normalize_article_id(d.metadata.get("article_id", "")) for d in docs]

    ctx_parts: List[str] = []
    for d in docs[:max(1, QA_TOP_K_FINAL)]:
        aid = normalize_article_id(d.metadata.get("article_id", "UNKNOWN"))
        txt = _truncate(d.page_content or "", QA_DOC_MAX_CHARS)
        ctx_parts.append(f"[{aid}]\n{txt}")

    context = "\n\n".join(ctx_parts).strip()

    prompt = build_qa_prompt_fast(q, context, sources)
    ans = llm_generate_qa(prompt).strip()

    final = f"{_QA_WARNING}\n\n{ans}"

    return {"mode": "QA", "answer": final, "articles": sources}
