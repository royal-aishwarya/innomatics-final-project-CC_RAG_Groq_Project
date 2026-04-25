"""
retriever.py — Query-time retrieval layer with confidence scoring.

Converts raw ChromaDB distances (cosine) into a [0, 1] confidence score and
decides whether the retrieved context is good enough to answer, or if we need
to escalate (HITL).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from rag_support_assistant.config import config
from rag_support_assistant.ingestion import Document
from rag_support_assistant.logging_utils import get_logger
from rag_support_assistant.vector_store import VectorStore

logger = get_logger(__name__)


@dataclass
class RetrievalResult:
    """
    Encapsulates what the retriever found for a query.

    Attributes:
        query:       Original user query.
        chunks:      Top-k retrieved Document chunks.
        scores:      Confidence score [0, 1] per chunk (1 = perfect match).
        top_score:   Highest confidence score among retrieved chunks.
        has_context: True when top_score ≥ similarity_threshold.
    """
    query: str
    chunks: List[Document]
    scores: List[float]
    top_score: float
    has_context: bool
    combined_context: str = field(init=False)

    def __post_init__(self) -> None:
        self.combined_context = "\n\n---\n\n".join(
            c.page_content for c in self.chunks
        )

    def __repr__(self) -> str:
        return (
            f"RetrievalResult(top_score={self.top_score:.3f}, "
            f"has_context={self.has_context}, chunks={len(self.chunks)})"
        )


class Retriever:
    """
    Retrieves relevant document chunks for a given query.

    Design notes:
    - Cosine distance is in [0, 2]; distance 0 = identical, 2 = opposite.
    - We convert to a similarity score:  score = 1 − (distance / 2)
    - Chunks below the similarity_threshold are considered low-confidence.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> None:
        self._store     = vector_store
        self._top_k     = top_k                or config.TOP_K_RESULTS
        self._threshold = similarity_threshold or config.SIMILARITY_THRESHOLD

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> RetrievalResult:
        """
        Retrieve top-k chunks for *query* and compute confidence scores.

        Returns a RetrievalResult with all metadata needed by the workflow.
        """
        raw = self._store.similarity_search(query, k=self._top_k)

        chunks: List[Document] = []
        scores: List[float]    = []

        for doc, distance in raw:
            # Convert cosine distance → similarity score in [0, 1]
            similarity = max(0.0, 1.0 - (distance / 2.0))
            if similarity >= self._threshold:
                chunks.append(doc)
                scores.append(round(similarity, 4))
                logger.debug("  chunk score=%.4f  src=%s", similarity, doc.metadata.get("source", "?"))

        top_score   = max(scores) if scores else 0.0
        has_context = bool(chunks)

        logger.info(
            "Retrieved %d/%d chunks above threshold %.2f  (top_score=%.4f)",
            len(chunks), self._top_k, self._threshold, top_score,
        )

        return RetrievalResult(
            query=query,
            chunks=chunks,
            scores=scores,
            top_score=top_score,
            has_context=has_context,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def format_context_for_prompt(self, result: RetrievalResult) -> str:
        """Return context formatted for insertion into an LLM prompt."""
        if not result.chunks:
            return "No relevant context found."

        sections = []
        for i, (chunk, score) in enumerate(zip(result.chunks, result.scores), start=1):
            src  = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", "?")
            sections.append(
                f"[Context {i} | source: {src}, page: {page}, score: {score:.2f}]\n"
                f"{chunk.page_content}"
            )
        return "\n\n".join(sections)
