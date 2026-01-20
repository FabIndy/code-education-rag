#!/usr/bin/env python3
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
