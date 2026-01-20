#!/usr/bin/env python3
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
