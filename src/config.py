# src/config.py
import os
import re
from pathlib import Path

# Paths
CHUNKS_PATH = Path("data/chunks_articles.jsonl")
DB_DIR = Path("db/faiss_code_edu_by_article")

# Embeddings
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM (QA)
LLM_MODEL_PATH = os.environ.get("LLM_MODEL_PATH", "models/model.gguf")
LLM_N_CTX = int(os.environ.get("LLM_N_CTX", "1024"))
LLM_N_THREADS = int(os.environ.get("LLM_N_THREADS", "10"))
LLM_N_BATCH = int(os.environ.get("LLM_N_BATCH", "128"))

QA_TOP_K_FINAL = int(os.environ.get("QA_TOP_K_FINAL", "2"))
QA_DOC_MAX_CHARS = int(os.environ.get("QA_DOC_MAX_CHARS", "700"))
QA_MAX_TOKENS = int(os.environ.get("QA_MAX_TOKENS", "160"))
QA_TEMPERATURE = float(os.environ.get("QA_TEMPERATURE", "0.2"))

ARTICLE_ID_RE = re.compile(
    r"\b(?:article\s+)?([LDR]\s?\d{1,4}(?:[.-]\d+){0,4})\b",
    flags=re.IGNORECASE,
)

EXPLAIN_TRIGGERS = [
    "synthèse", "synthese", "points clés", "points cles",
    "extraits", "extrait", "résumé extractif", "resume extractif",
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

REFUSAL = "Je ne peux pas répondre avec certitude à partir des articles fournis."

SYNTHESIS_REFUSAL = (
    "Pour produire une synthèse extractive, indique un identifiant d’article (ex : D422-5). "
    "Sinon, commence par : \"Quels articles parlent de … ?\""
)

QA_WARNING = (
    "Mode QA (interprétation) : la réponse ci-dessous est rédigée par un modèle IA sur CPU. "
    "Elle peut être incomplète ou imprécise. Vérifie toujours sur le texte exact des articles."
)
