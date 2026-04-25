"""
service.py — High-level RAGService facade used by both CLI and Streamlit UI.

Instantiates all sub-systems once and exposes a single `ask()` method.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from rag_support_assistant.config import config
from rag_support_assistant.hitl_store import HITLStore, HITLTicket
from rag_support_assistant.llm_service import LLMService
from rag_support_assistant.logging_utils import get_logger
from rag_support_assistant.retriever import Retriever
from rag_support_assistant.vector_store import VectorStore
from rag_support_assistant.workflow import GraphState, build_workflow

logger = get_logger(__name__)


@dataclass
class QueryResponse:
    """The structured result returned to callers of RAGService.ask()."""
    query:             str
    answer:            str
    intent:            str
    has_context:       bool
    ticket_id:         Optional[str]
    node_trace:        List[str]
    top_score:         float


class RAGService:
    """
    Facade that wires together the full RAG + HITL pipeline.

    Usage:
        service = RAGService()
        response = service.ask("Where is my order?")
        print(response.answer)
    """

    def __init__(self) -> None:
        logger.info("Initialising RAGService …")
        self._vector_store = VectorStore()
        self._retriever    = Retriever(self._vector_store)
        self._llm          = LLMService()
        self._hitl_store   = HITLStore()
        self._graph        = build_workflow(self._llm, self._retriever, self._hitl_store)
        logger.info("RAGService ready.")

    # ── Core API ──────────────────────────────────────────────────────────────

    def ask(self, query: str) -> QueryResponse:
        """
        Process a user query through the full LangGraph workflow.

        Args:
            query: Natural-language customer question.

        Returns:
            QueryResponse with answer, intent, ticket ID (if escalated), etc.
        """
        if not query.strip():
            return QueryResponse(
                query=query, answer="Please enter a valid question.",
                intent="unknown", has_context=False,
                ticket_id=None, node_trace=[], top_score=0.0,
            )

        initial_state: GraphState = {
            "query":      query,
            "node_trace": [],
        }

        final_state: GraphState = self._graph.invoke(initial_state)

        retrieval = final_state.get("retrieval_result")
        top_score = retrieval.top_score if retrieval else 0.0

        return QueryResponse(
            query      = query,
            answer     = final_state.get("answer", "No answer generated."),
            intent     = final_state.get("intent", "unknown"),
            has_context= final_state.get("has_context", False),
            ticket_id  = final_state.get("ticket_id"),
            node_trace = final_state.get("node_trace", []),
            top_score  = top_score,
        )

    # ── HITL Management ───────────────────────────────────────────────────────

    def get_pending_tickets(self) -> List[HITLTicket]:
        return self._hitl_store.get_pending_tickets()

    def resolve_ticket(self, ticket_id: str, response: str) -> Optional[HITLTicket]:
        return self._hitl_store.resolve_ticket(ticket_id, response)

    def all_tickets(self) -> List[HITLTicket]:
        return self._hitl_store.all_tickets()

    # ── Vector Store Access ───────────────────────────────────────────────────

    @property
    def vector_store(self) -> VectorStore:
        return self._vector_store

    @property
    def document_count(self) -> int:
        return self._vector_store.count
