# src/resources.py
from __future__ import annotations

from typing import Optional
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from llama_cpp import Llama

from src.config import DB_DIR, EMBED_MODEL, LLM_MODEL_PATH, LLM_N_CTX, LLM_N_THREADS, LLM_N_BATCH



_VS: Optional[FAISS] = None
_LLM: Optional[Llama] = None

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

def get_llm() -> Llama:
    global _LLM
    if _LLM is None:
        _LLM = Llama(
            model_path=LLM_MODEL_PATH,
            n_ctx=LLM_N_CTX,
            n_threads=LLM_N_THREADS,
            n_batch=LLM_N_BATCH,
            verbose=False,
        )
    return _LLM
