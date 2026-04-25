"""
workflow.py — LangGraph-based workflow engine for the RAG support assistant.

Graph topology:

    [START]
       │
       ▼
  ┌─────────────────┐
  │  intent_node    │  ← Classify query intent
  └────────┬────────┘
           │
    ┌──────┴──────┐
    │             │
    ▼             ▼
[escalate]   [in_scope / out_of_scope]
    │                   │
    ▼                   ▼
 hitl_node       retrieve_node
    │                   │
    ▼                   ▼
  [END]          generate_node
                        │
                        ▼
                      [END]

Conditional edges:
  intent_node  → "escalate"     → hitl_node
               → "in_scope"     → retrieve_node
               → "out_of_scope" → generate_node (returns canned response)

State is a TypedDict shared across all nodes.
"""
from __future__ import annotations

from typing import TypedDict, Optional, List
from datetime import datetime

from langgraph.graph import StateGraph, START, END

from rag_support_assistant.hitl_store import HITLStore
from rag_support_assistant.llm_service import Intent, LLMService
from rag_support_assistant.logging_utils import get_logger
from rag_support_assistant.retriever import Retriever, RetrievalResult

logger = get_logger(__name__)


# ── Shared State Schema ───────────────────────────────────────────────────────

class GraphState(TypedDict, total=False):
    # Input
    query:            str

    # Set by intent_node
    intent:           str              # Intent enum value

    # Set by retrieve_node
    retrieval_result: Optional[RetrievalResult]
    has_context:      bool

    # Set by generate_node / hitl_node
    answer:           str

    # HITL fields
    ticket_id:        Optional[str]
    escalation_reason: Optional[str]

    # Audit
    node_trace:       List[str]


# ── Node Implementations ──────────────────────────────────────────────────────

def make_intent_node(llm: LLMService):
    """Classify the query intent."""

    def intent_node(state: GraphState) -> GraphState:
        query  = state["query"]
        intent = llm.detect_intent(query)
        logger.info("[intent_node] query='%s…'  intent=%s", query[:60], intent.value)
        return {
            **state,
            "intent":     intent.value,
            "node_trace": state.get("node_trace", []) + ["intent_node"],
        }

    return intent_node


def make_retrieve_node(retriever: Retriever):
    """Retrieve relevant document chunks from ChromaDB."""

    def retrieve_node(state: GraphState) -> GraphState:
        result = retriever.retrieve(state["query"])
        logger.info("[retrieve_node] %r", result)
        return {
            **state,
            "retrieval_result": result,
            "has_context":      result.has_context,
            "node_trace":       state.get("node_trace", []) + ["retrieve_node"],
        }

    return retrieve_node


def make_generate_node(llm: LLMService):
    """Generate an answer from retrieved context (or out-of-scope canned reply)."""

    def generate_node(state: GraphState) -> GraphState:
        intent = state.get("intent", Intent.IN_SCOPE.value)

        if intent == Intent.OUT_OF_SCOPE.value:
            answer = LLMService.out_of_scope_response()
        else:
            result = state.get("retrieval_result")
            if result is None:
                answer = "I could not retrieve relevant information. Please try rephrasing."
            else:
                answer = llm.generate_answer(result)

        logger.info("[generate_node] answer=%d chars", len(answer))
        return {
            **state,
            "answer":     answer,
            "node_trace": state.get("node_trace", []) + ["generate_node"],
        }

    return generate_node


def make_hitl_node(hitl_store: HITLStore):
    """Create a HITL escalation ticket and set a holding answer."""

    def hitl_node(state: GraphState) -> GraphState:
        reason = _escalation_reason(state["query"])
        ticket = hitl_store.create_ticket(query=state["query"], reason=reason)

        answer = (
            f"Your query has been escalated to our support team. "
            f"A specialist will reach out to you shortly.\n\n"
            f"📋 Ticket ID: **{ticket.ticket_id}**\n"
            f"You can reference this ID for follow-up."
        )
        logger.info("[hitl_node] Escalated — ticket %s", ticket.ticket_id)
        return {
            **state,
            "answer":           answer,
            "ticket_id":        ticket.ticket_id,
            "escalation_reason": reason,
            "node_trace":       state.get("node_trace", []) + ["hitl_node"],
        }

    return hitl_node


def _escalation_reason(query: str) -> str:
    """Derive a human-readable escalation reason from the query."""
    q = query.lower()
    if any(k in q for k in ("fraud", "stolen", "scam")):
        return "Potential fraud / security concern"
    if any(k in q for k in ("legal", "lawsuit", "sue")):
        return "Legal / compliance concern"
    if any(k in q for k in ("refund", "dispute", "chargeback")):
        return "Financial dispute / refund request"
    if any(k in q for k in ("manager", "supervisor", "escalate")):
        return "Customer explicitly requested escalation"
    return "Complex / sensitive query requiring human review"


# ── Routing Functions ─────────────────────────────────────────────────────────

def route_after_intent(state: GraphState) -> str:
    """Decide next node after intent classification."""
    intent = state.get("intent", Intent.IN_SCOPE.value)
    if intent == Intent.ESCALATE.value:
        return "hitl_node"
    if intent == Intent.OUT_OF_SCOPE.value:
        return "generate_node"     # generate_node handles out-of-scope too
    return "retrieve_node"


# ── Graph Builder ─────────────────────────────────────────────────────────────

def build_workflow(
    llm:        LLMService,
    retriever:  Retriever,
    hitl_store: HITLStore,
) -> StateGraph:
    """
    Construct and compile the LangGraph StateGraph.

    Returns the compiled graph ready to be invoked.
    """
    builder = StateGraph(GraphState)

    # Register nodes
    builder.add_node("intent_node",   make_intent_node(llm))
    builder.add_node("retrieve_node", make_retrieve_node(retriever))
    builder.add_node("generate_node", make_generate_node(llm))
    builder.add_node("hitl_node",     make_hitl_node(hitl_store))

    # Entry point
    builder.add_edge(START, "intent_node")

    # Conditional routing after intent classification
    builder.add_conditional_edges(
        "intent_node",
        route_after_intent,
        {
            "hitl_node":     "hitl_node",
            "retrieve_node": "retrieve_node",
            "generate_node": "generate_node",
        },
    )

    # After retrieval → generate
    builder.add_edge("retrieve_node", "generate_node")

    # Terminal nodes → END
    builder.add_edge("generate_node", END)
    builder.add_edge("hitl_node",     END)

    return builder.compile()
