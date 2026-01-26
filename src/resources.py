# src/resources.py
from __future__ import annotations

from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from llama_cpp import Llama

from src.config import (
    DB_DIR,
    EMBED_MODEL,
    LLM_MODEL_PATH,
    LLM_N_CTX,
    LLM_N_THREADS,
    LLM_N_BATCH,
)


_VS: Optional[FAISS] = None
_LLM: Optional[Llama] = None


def _assert_vectorstore_files(db_dir: Path) -> None:
    """Vérifie que le répertoire FAISS contient les fichiers nécessaires."""
    if not db_dir.exists() or not db_dir.is_dir():
        raise RuntimeError(
            f"Vectorstore introuvable : {db_dir}\n"
            "Attendu : un dossier contenant un index FAISS (ex: index.faiss, index.pkl)."
        )

    faiss_file = db_dir / "index.faiss"
    pkl_file = db_dir / "index.pkl"

    if not faiss_file.exists() or not pkl_file.exists():
        raise RuntimeError(
            f"Vectorstore incomplet dans {db_dir}\n"
            f"Fichiers attendus : {faiss_file.name} et {pkl_file.name}"
        )


def get_vectorstore() -> FAISS:
    """
    Charge FAISS + embeddings UNE fois (lazy-loading).
    IMPORTANT : coûteux (CPU + I/O). Ne l'appelle que si nécessaire (QA).
    """
    global _VS
    if _VS is not None:
        return _VS

    db_dir = Path(DB_DIR)
    _assert_vectorstore_files(db_dir)

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    _VS = FAISS.load_local(
        str(db_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return _VS


def _assert_llm_file(model_path: Path) -> None:
    """Vérifie que le modèle GGUF est présent."""
    if not model_path.exists() or not model_path.is_file():
        raise RuntimeError(
            f"Modèle GGUF introuvable : {model_path}\n"
            "Assure-toi que app.py a bien téléchargé/copier le modèle dans models/ "
            "ou que LLM_MODEL_PATH pointe vers un fichier GGUF valide."
        )


def get_llm() -> Llama:
    """
    Charge le modèle GGUF UNE fois (lazy-loading).
    IMPORTANT : coûteux. Ne l'appelle que pour SUMMARY_AI et QA.
    """
    global _LLM
    if _LLM is not None:
        return _LLM

    model_path = Path(LLM_MODEL_PATH)
    _assert_llm_file(model_path)

    _LLM = Llama(
        model_path=str(model_path),
        n_ctx=int(LLM_N_CTX),
        n_threads=int(LLM_N_THREADS),
        n_batch=int(LLM_N_BATCH),
        verbose=False,  # garde HF plus propre
    )
    return _LLM
