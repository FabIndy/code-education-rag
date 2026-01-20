#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
generate_modules_from_rag_core.py

Génère 4 fichiers :
- list.py
- fulltext.py
- synthesis.py
- qa.py

Ces modules reprennent fidèlement la logique actuelle de rag_core.py, mais en la rendant modulaire.
Ils sont conçus pour être importés par rag_core.py ensuite (étape suivante).
"""

from __future__ import annotations

from pathlib import Path


LIST_PY = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
list.py — Mode LIST (FAISS, rapide, sans LLM)

Objectif produit :
- Rappel (recall) prioritaire au premier niveau
- 2 passes : strict puis fallback pour éviter "0 résultat"
- Garde-fou lexical optionnel mais relâchable (fallback)

Origine : extraction de la logique LIST depuis rag_core.py
"""

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


# ==================== CONFIG ====================

@dataclass(frozen=True)
class ListConfig:
    # --- LIST (FIABILITÉ) ---
    list_k: int = int(os.environ.get("LIST_K", "30"))
    list_max_articles: int = int(os.environ.get("LIST_MAX_ARTICLES", "8"))

    # Seuil sur distance FAISS (plus petit = meilleur).
    # Par défaut : tolérant (sinon LIST tombe à 0 trop facilement).
    list_score_threshold: float = float(os.environ.get("LIST_SCORE_THRESHOLD", "0.80"))

    # Lexical guard : utile, mais doit être "fallbackable"
    list_require_lexical_match: bool = (os.environ.get("LIST_REQUIRE_LEXICAL_MATCH", "1") == "1")
    list_min_keywords: int = int(os.environ.get("LIST_MIN_KEYWORDS", "1"))

    # Fallback si 0 résultat : on relâche le lexical et/ou le seuil
    list_fallback_relax_lexical: bool = (os.environ.get("LIST_FALLBACK_RELAX_LEXICAL", "1") == "1")
    list_fallback_score_threshold: float = float(os.environ.get("LIST_FALLBACK_SCORE_THRESHOLD", "1.10"))


# ==================== LIST: KEYWORDS GUARD ====================

_STOPWORDS_FR = {
    "de", "des", "du", "la", "le", "les", "un", "une", "et", "ou", "a", "à",
    "au", "aux", "dans", "sur", "pour", "par", "avec", "sans", "ce", "cet",
    "cette", "ces", "qui", "que", "quoi", "dont", "est", "sont", "être",
    "peut", "peuvent", "doit", "doivent", "article", "articles",
    "code", "education", "éducation", "l'", "d'", "du", "des"
}

def _simple_singularize(token: str) -> str:
    # mini heuristique : conseils -> conseil, classes -> classe
    if token.endswith("s") and len(token) >= 5:
        return token[:-1]
    return token

def extract_keywords_for_list(theme_query: str, list_triggers: List[str]) -> List[str]:
    ql = (theme_query or "").lower()
    for t in list_triggers:
        ql = ql.replace(t, " ")

    toks = re.findall(r"[a-z0-9àâäçéèêëîïôöùûüÿ\-]{3,}", ql, flags=re.IGNORECASE)
    toks = [t.strip("-") for t in toks if t.strip("-")]

    out = []
    for t in toks:
        t = _simple_singularize(t)
        if t in _STOPWORDS_FR:
            continue
        if len(t) < 3:
            continue
        out.append(t)

    seen = set()
    uniq = []
    for t in out:
        if t in seen:
            continue
        seen.add(t)
        uniq.append(t)
    return uniq

def lexical_match(doc_text: str, keywords: List[str], min_hits: int) -> bool:
    if not keywords:
        return False
    low = (doc_text or "").lower()
    hits = 0
    for kw in keywords:
        if kw in low:
            hits += 1
            if hits >= min_hits:
                return True
    return False


# ==================== CORE LIST ====================

def list_articles(
    theme_query: str,
    *,
    vs: Any,
    normalize_article_id,
    list_triggers: List[str],
    cfg: ListConfig | None = None,
) -> Dict[str, Any]:
    """
    vs: un vectorstore LangChain FAISS déjà chargé (similarity_search_with_score dispo)
    normalize_article_id: fonction fournie par rag_core (ou équivalent)
    list_triggers: liste des triggers LIST (définie dans rag_core)
    """
    cfg = cfg or ListConfig()

    keywords = extract_keywords_for_list(theme_query, list_triggers)

    # Enrichissement léger pour embedding
    list_query = f"articles sur {theme_query}"

    scored_docs: List[Tuple[Any, float]] = vs.similarity_search_with_score(list_query, k=cfg.list_k)

    def run_pass(score_threshold: float, require_lexical: bool) -> List[str]:
        kept: List[Tuple[str, float]] = []
        for d, score in scored_docs:
            aid = normalize_article_id(d.metadata.get("article_id", ""))
            if not aid:
                continue

            if score > score_threshold:
                continue

            if require_lexical and keywords:
                if not lexical_match(d.page_content or "", keywords, cfg.list_min_keywords):
                    continue

            kept.append((aid, score))

        kept_sorted = sorted(kept, key=lambda x: x[1])  # meilleur d'abord
        seen = set()
        out: List[str] = []
        for aid, _ in kept_sorted:
            if aid in seen:
                continue
            seen.add(aid)
            out.append(aid)
            if len(out) >= cfg.list_max_articles:
                break
        return out

    # Pass 1 : strict
    articles = run_pass(cfg.list_score_threshold, cfg.list_require_lexical_match)

    # Pass 2 : fallback (on veut éviter "0 résultat")
    if not articles and cfg.list_fallback_relax_lexical:
        articles = run_pass(cfg.list_fallback_score_threshold, False)

        if articles:
            msg = (
                "Résultats approximatifs : le thème ne correspond pas textuellement aux passages indexés.\n"
                "Conseil : précise (ex : « conseil de classe composition » / « vacances scolaires calendrier »), "
                "puis vérifie via « Texte exact »."
            )
            return {"mode": "LIST", "answer": msg, "articles": articles}

    if not articles:
        msg = (
            "Je n’ai pas trouvé d’articles suffisamment pertinents pour ce thème.\n"
            "Conseil : précise ta demande (ex : « conseil de classe composition », "
            "« vacances scolaires calendrier ») ou utilise « Question (QA) » (plus lent)."
        )
        return {"mode": "LIST", "answer": msg, "articles": []}

    return {"mode": "LIST", "answer": "", "articles": articles}
'''


FULLTEXT_PY = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
fulltext.py — Mode FULLTEXT (texte exact depuis JSONL, sans LLM)

Origine : extraction de load_article_text depuis rag_core.py.
"""

import json
from pathlib import Path
from typing import Optional


def normalize_article_id(raw: str) -> str:
    return raw.strip().upper().replace(" ", "").replace(".", "-")


def load_article_text(article_id: str, chunks_path: Path) -> Optional[str]:
    """
    Recherche l'article_id dans chunks_path (JSONL) et renvoie le texte exact.
    """
    if not chunks_path.exists():
        raise FileNotFoundError(f"Fichier chunks introuvable : {chunks_path}")

    article_id = normalize_article_id(article_id)

    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            aid = normalize_article_id(obj.get("article_id", ""))
            if aid == article_id:
                return (obj.get("text") or "").strip()
    return None
'''


SYNTHESIS_PY = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
synthesis.py — Mode SYNTHÈSE extractive (déterministe, sans reformulation)

Objectif :
- Extraire des segments pertinents du texte de l’article
- Zéro hallucination : on ne "rédige" pas, on sélectionne

Origine : extraction de extractive_summary depuis rag_core.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
import re


# ==================== CONFIG ====================

@dataclass(frozen=True)
class SynthesisConfig:
    extract_max_segments: int = 5
    extract_max_chars_total: int = 900
    extract_min_seg_len: int = 30
    extract_max_seg_len: int = 420


# ==================== HEURISTICS ====================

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


# ==================== PUBLIC API ====================

def extractive_summary(article_id: str, article_text: str, cfg: SynthesisConfig | None = None) -> str:
    cfg = cfg or SynthesisConfig()

    segs = _split_into_segments(article_text)
    cleaned: List[str] = []
    for s in segs:
        s = " ".join(s.split())
        if len(s) < cfg.extract_min_seg_len:
            continue
        if len(s) > cfg.extract_max_seg_len:
            s = s[:cfg.extract_max_seg_len].rstrip() + "…"
        cleaned.append(s)

    if not cleaned:
        return f"Synthèse impossible : texte vide ou non exploitable.\n\nArticles cités : {article_id}"

    scored = sorted((((_score_segment(s)), s) for s in cleaned), key=lambda x: x[0], reverse=True)

    picked = [s for (sc, s) in scored if sc > 0][:cfg.extract_max_segments]
    if not picked:
        picked = cleaned[:min(cfg.extract_max_segments, len(cleaned))]

    out_parts = []
    total = 0
    for s in picked:
        if total + len(s) > cfg.extract_max_chars_total and out_parts:
            break
        out_parts.append(f"- {s}")
        total += len(s)

    body = (
        "Synthèse (extraits du texte, sans reformulation) :\n"
        + "\n".join(out_parts)
    )
    return f"{body}\n\nArticles cités : {article_id}"
'''


QA_PY = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
qa.py — Mode QA (interprétatif, LLM CPU, plus lent)

Origine :
- build_qa_prompt_fast
- _truncate
- wrapper llm_generate_qa (dépend d'un objet Llama instancié ailleurs)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List


# ==================== CONFIG ====================

@dataclass(frozen=True)
class QAConfig:
    qa_top_k_final: int = int(os.environ.get("QA_TOP_K_FINAL", "2"))
    qa_doc_max_chars: int = int(os.environ.get("QA_DOC_MAX_CHARS", "700"))
    qa_max_tokens: int = int(os.environ.get("QA_MAX_TOKENS", "160"))
    qa_temperature: float = float(os.environ.get("QA_TEMPERATURE", "0.2"))


# ==================== PROMPT UTILS ====================

def truncate_text(s: str, n: int) -> str:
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
- Réponse courte, pratique, 6-10 phrases max.

QUESTION :
{question}

CONTEXTE :
{context}

Indique à la fin : "Sources (articles) : {src}"
"""


# ==================== LLM CALL ====================

def llm_generate_qa(llm, prompt: str, cfg: QAConfig | None = None) -> str:
    """
    llm: instance llama_cpp.Llama créée ailleurs (ex: dans rag_core).
    """
    cfg = cfg or QAConfig()
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=cfg.qa_temperature,
        max_tokens=cfg.qa_max_tokens,
    )
    return out["choices"][0]["message"]["content"].strip()
'''


def write_file(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def main() -> None:
    # Hypothèse : tu lances ce script depuis le dossier qui contient rag_core.py
    here = Path(__file__).resolve().parent

    targets = {
        "list.py": LIST_PY,
        "fulltext.py": FULLTEXT_PY,
        "synthesis.py": SYNTHESIS_PY,
        "qa.py": QA_PY,
    }

    for name, content in targets.items():
        out = here / name
        if out.exists():
            raise FileExistsError(f"{out} existe déjà — supprime-le ou renomme-le avant génération.")
        write_file(out, content)

    print("OK — fichiers générés :")
    for name in targets:
        print(f" - {name}")


if __name__ == "__main__":
    main()
