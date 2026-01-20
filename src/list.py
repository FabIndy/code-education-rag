# src/list.py
from __future__ import annotations
from typing import Dict, List, Tuple
import re


# -----------------------------
# Configuration algorithmique
# -----------------------------

MAX_NGRAM = 5
MIN_DOC_FREQ = 2

WINDOW = 80
SCORE_THRESHOLD = 60


# -----------------------------
# Normalisation & tokens
# -----------------------------

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[’']", " ", text)
    text = re.sub(r"[^a-zàâçéèêëîïôûùüÿñæœ\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    return text.split()


def generate_ngrams(tokens: List[str]) -> List[Tuple[str, int]]:
    ngrams = []
    n = len(tokens)
    for size in range(1, min(MAX_NGRAM, n) + 1):
        for i in range(n - size + 1):
            seg = " ".join(tokens[i : i + size])
            ngrams.append((seg, size))
    return ngrams


# -----------------------------
# Phrase pivot (corpus-driven)
# -----------------------------

def extract_phrase_pivot(query: str, articles: Dict[str, str]) -> str | None:
    q_norm = normalize(query)
    tokens = tokenize(q_norm)
    candidates = generate_ngrams(tokens)

    stats = []

    for seg, size in candidates:
        seg_re = re.compile(rf"\b{re.escape(seg)}\b")
        doc_freq = 0

        for text in articles.values():
            if seg_re.search(normalize(text)):
                doc_freq += 1

        if doc_freq >= MIN_DOC_FREQ:
            stats.append((seg, size, doc_freq))

    if not stats:
        return None

    # priorité : longueur > doc_freq
    stats.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return stats[0][0]


# -----------------------------
# Centralité normative
# -----------------------------

def centrality_factor(text: str, pivot: str) -> float:
    text_norm = normalize(text)
    pivot_norm = normalize(pivot)

    idx = text_norm.find(pivot_norm)
    if idx == -1:
        return 0.0

    pos = idx / max(len(text_norm), 1)

    if pos <= 0.20:
        return 1.4
    if pos <= 0.40:
        return 1.2
    if pos <= 0.60:
        return 1.0
    if pos <= 0.80:
        return 0.8
    return 0.6


# -----------------------------
# Score lexical
# -----------------------------

def lexical_score(text: str, pivot: str) -> int:
    text_norm = normalize(text)
    pivot_norm = normalize(pivot)

    score = 0
    for m in re.finditer(rf"\b{re.escape(pivot_norm)}\b", text_norm):
        start = max(0, m.start() - WINDOW)
        end = min(len(text_norm), m.end() + WINDOW)
        score += (end - start)

    return score


# -----------------------------
# API principale LIST
# -----------------------------

def list_articles(query: str, articles: Dict[str, str], top_k: int = 15) -> List[str]:
    pivot = extract_phrase_pivot(query, articles)
    if not pivot:
        return []

    scored = []

    for aid, text in articles.items():
        s_lex = lexical_score(text, pivot)
        if s_lex == 0:
            continue

        factor = centrality_factor(text, pivot)
        s_final = s_lex * factor

        if s_final >= SCORE_THRESHOLD:
            scored.append((aid, s_final))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [aid for aid, _ in scored[:top_k]]
