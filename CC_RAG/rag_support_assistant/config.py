"""
config.py — Centralised settings loaded from environment variables.
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # ── API Keys ──────────────────────────────────────────────────────────────
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "ecommerce_support")

    # ── Document ingestion ────────────────────────────────────────────────────
    PDF_DIR: str = os.getenv("PDF_DIR", "./documents")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # ── LLM ───────────────────────────────────────────────────────────────────
    LLM_MODEL: str = os.getenv("LLM_MODEL", "llama3-8b-8192")
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "1024"))
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.3"))

    # ── Retrieval ─────────────────────────────────────────────────────────────
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "4"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.4"))

    # ── HITL ──────────────────────────────────────────────────────────────────
    HITL_STORE_PATH: str = os.getenv("HITL_STORE_PATH", "./hitl_store.json")
    ESCALATION_KEYWORDS: list = [
        kw.strip()
        for kw in os.getenv(
            "ESCALATION_KEYWORDS",
            "refund,legal,lawsuit,fraud,stolen,complaint,escalate,supervisor,manager",
        ).split(",")
    ]

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "./logs/app.log")


config = Config()
