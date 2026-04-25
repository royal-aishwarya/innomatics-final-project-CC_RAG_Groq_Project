"""
vector_store.py — ChromaDB wrapper for storing and querying document embeddings.

Embeddings are generated with sentence-transformers (all-MiniLM-L6-v2) — a
lightweight, free model that runs entirely on-device (no API key required).
"""
from __future__ import annotations

import uuid
from typing import List, Tuple

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from rag_support_assistant.config import config
from rag_support_assistant.ingestion import Document
from rag_support_assistant.logging_utils import get_logger

logger = get_logger(__name__)

# Embedding model — downloaded once, cached locally
_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class VectorStore:
    """
    Thin wrapper around ChromaDB that handles:
    - Embedding generation (sentence-transformers)
    - Persistent storage of chunk vectors
    - Similarity search returning top-k documents
    """

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        self._persist_dir      = persist_dir      or config.CHROMA_PERSIST_DIR
        self._collection_name  = collection_name  or config.CHROMA_COLLECTION_NAME

        logger.info("Loading embedding model: %s", _EMBEDDING_MODEL_NAME)
        self._embedder = SentenceTransformer(_EMBEDDING_MODEL_NAME)

        self._client = chromadb.PersistentClient(
            path=self._persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},   # cosine similarity
        )
        logger.info(
            "ChromaDB ready — collection '%s' has %d documents",
            self._collection_name,
            self._collection.count(),
        )

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Document]) -> None:
        """Embed and store a list of Document chunks."""
        if not documents:
            logger.warning("add_documents called with empty list; nothing to store.")
            return

        texts     = [d.page_content for d in documents]
        metadatas = [d.metadata     for d in documents]
        ids       = [str(uuid.uuid4()) for _ in documents]

        logger.info("Embedding %d chunk(s) …", len(texts))
        embeddings = self._embedder.encode(texts, show_progress_bar=True).tolist()

        # Upsert in batches of 500 to respect ChromaDB limits
        batch_size = 500
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self._collection.upsert(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )

        logger.info("Stored %d chunks in ChromaDB collection '%s'.", len(ids), self._collection_name)

    def clear(self) -> None:
        """Delete and recreate the collection (full reset)."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Collection '%s' cleared.", self._collection_name)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def similarity_search(
        self,
        query: str,
        k: int | None = None,
    ) -> List[Tuple[Document, float]]:
        """
        Return the top-k most similar documents and their cosine distances.

        Args:
            query: Natural-language user query.
            k:     Number of results (default: config.TOP_K_RESULTS).

        Returns:
            List of (Document, distance) tuples, sorted by ascending distance
            (lower = more similar for cosine distance).
        """
        top_k = k or config.TOP_K_RESULTS
        query_embedding = self._embedder.encode([query]).tolist()

        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        output: List[Tuple[Document, float]] = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append((Document(page_content=text, metadata=meta), float(dist)))

        return output

    @property
    def count(self) -> int:
        return self._collection.count()
