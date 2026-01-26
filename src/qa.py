#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
qa.py — Mode QA (interprétatif, LLM CPU, plus lent)

Objectif :
- Construire un prompt QA rapide et "prudent"
- Fournir un wrapper d'appel LLM (llama_cpp.Llama) instancié ailleurs
- Fournir une utilitaire de tronquage de contexte
- (ajout) Construire un prompt de Résumé IA (SUMMARY_AI), pour réutiliser le même moteur LLM
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List


# ==================== CONFIG ====================

@dataclass(frozen=True)
class QAConfig:
    # QA
    qa_top_k_final: int = int(os.environ.get("QA_TOP_K_FINAL", "2"))
    qa_doc_max_chars: int = int(os.environ.get("QA_DOC_MAX_CHARS", "700"))
    qa_max_tokens: int = int(os.environ.get("QA_MAX_TOKENS", "160"))
    qa_temperature: float = float(os.environ.get("QA_TEMPERATURE", "0.2"))


# ==================== TEXT UTILS ====================

def truncate_text(s: str, n: int) -> str:
    """Tronque une chaîne à n caractères, avec un marqueur explicite."""
    if not s:
        return ""
    s = s.strip()
    return s if len(s) <= n else s[:n].rstrip() + "\n[...]\n"


# ==================== PROMPTS ====================

def build_qa_prompt_fast(question: str, context: str, sources: List[str]) -> str:
    """
    Prompt QA court :
    - s'appuie sur le contexte fourni
    - refuse clairement si l'info n'est pas présente
    - impose une réponse brève
    """
    src = ", ".join(sources) if sources else "Aucune"
    return f"""Tu es un assistant qui aide à comprendre le Code de l'éducation (France).

CONTRAINTE :
- Appuie-toi STRICTEMENT sur le CONTEXTE fourni.
- Si l'information n'est pas dans le contexte, dis-le clairement (sans inventer).
- Réponse courte, pratique, 6 à 10 phrases max.
- Ne cite pas de sources externes, uniquement les articles fournis.

QUESTION :
{question}

CONTEXTE :
{context}

Indique à la fin exactement : "Sources (articles) : {src}"
"""


def build_summary_prompt(article_id: str, article_text: str) -> str:
    """
    Prompt Résumé IA (SUMMARY_AI).
    - Résumé reformulé (contrairement à SYNTHESIS qui est extractif)
    - Zéro invention : si ce n'est pas dans le texte, ne pas l'ajouter
    - Format en puces, concis
    """
    return f"""Tu aides un professionnel à lire rapidement un article du Code de l'éducation (France).

TÂCHE : produire un résumé fidèle et utile de l'article, sans inventer.

RÈGLES :
- Ne mentionne QUE des informations présentes dans le texte.
- Pas d'ajout d'information extérieure.
- 4 à 8 puces maximum.
- Style neutre, factuel.
- Si le texte est très court, reformule simplement l'idée centrale en 2 à 4 puces.
- N'ajoute pas de conclusion, pas de conseils, pas d'interprétation.

ARTICLE {article_id} (texte officiel) :
{article_text}
"""


# ==================== LLM CALL ====================

def llm_generate_qa(llm, prompt: str, cfg: QAConfig | None = None) -> str:
    """
    llm: instance llama_cpp.Llama créée ailleurs (ex: dans resources.py ou rag_core.py)

    Remarque :
    - On utilise create_chat_completion pour les modèles instruct/chat.
    - Les paramètres doivent rester bas (température faible) pour limiter les dérives.
    """
    cfg = cfg or QAConfig()

    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=cfg.qa_temperature,
        max_tokens=cfg.qa_max_tokens,
    )
    return out["choices"][0]["message"]["content"].strip()
