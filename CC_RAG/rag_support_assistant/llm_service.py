"""
llm_service.py — Groq LLM integration for intent detection and answer generation.

Groq provides FREE, ultra-fast inference for open-source models like LLaMA3.
Get your free API key at: https://console.groq.com
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from groq import Groq

from rag_support_assistant.config import config
from rag_support_assistant.logging_utils import get_logger
from rag_support_assistant.retriever import RetrievalResult

logger = get_logger(__name__)


class Intent(str, Enum):
    IN_SCOPE     = "in_scope"
    ESCALATE     = "escalate"
    OUT_OF_SCOPE = "out_of_scope"


SYSTEM_PROMPT = """You are a friendly and knowledgeable e-commerce customer support assistant.
Your role is to help customers with questions about orders, shipping, returns, products, payments, and account management.

Guidelines:
- Answer ONLY using the context provided below. Do not hallucinate or make up information.
- If the context does not contain enough information, say so honestly.
- Be concise, empathetic, and professional.
- If the customer is upset or the issue is complex (legal, fraud, financial dispute), recommend human escalation.
- Format your response clearly using short paragraphs or bullet points where appropriate.
"""

ANSWER_PROMPT_TEMPLATE = """
CONTEXT FROM KNOWLEDGE BASE:
{context}

CUSTOMER QUERY:
{query}

Please answer the customer's query based strictly on the context above.
If the context is insufficient, say: "I don't have enough information to answer this accurately. Please contact our support team directly."
"""

INTENT_PROMPT_TEMPLATE = """Classify the following customer support query.

Query: "{query}"

Escalation keywords found: {keywords_found}

Classify as exactly ONE word:
- "in_scope" — normal support question about orders, returns, shipping, products, payments, accounts
- "escalate" — needs human agent: fraud, legal threat, harassment, sensitive complaint, explicit escalation request
- "out_of_scope" — completely unrelated to e-commerce support

Reply with ONLY one word: in_scope OR escalate OR out_of_scope"""


class LLMService:
    """Groq-powered LLM service for intent detection and answer generation."""

    def __init__(self) -> None:
        if not config.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set!\n"
                "Get your FREE key at: https://console.groq.com\n"
                "Then add it to your .env file: GROQ_API_KEY=your_key_here"
            )
        self._client = Groq(api_key=config.GROQ_API_KEY)
        self._model  = config.LLM_MODEL
        logger.info("LLMService initialised with Groq model: %s", self._model)

    # ── Intent Detection ──────────────────────────────────────────────────────

    def detect_intent(self, query: str) -> Intent:
        """
        Classify query intent.
        Step 1: Fast keyword pre-screen (no API call).
        Step 2: Groq LLM classification for ambiguous queries.
        """
        query_lower = query.lower()
        keywords_found = [kw for kw in config.ESCALATION_KEYWORDS if kw in query_lower]

        if keywords_found:
            logger.info("Escalation keywords detected: %s", keywords_found)
            return Intent.ESCALATE

        prompt = INTENT_PROMPT_TEMPLATE.format(
            query=query,
            keywords_found=keywords_found or "none",
        )

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=10,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.choices[0].message.content.strip().lower()
            logger.debug("Intent response: '%s'", raw)

            if "escalate" in raw:
                return Intent.ESCALATE
            if "out_of_scope" in raw or "out of scope" in raw:
                return Intent.OUT_OF_SCOPE
            return Intent.IN_SCOPE

        except Exception as exc:
            logger.error("Intent detection failed: %s — defaulting IN_SCOPE", exc)
            return Intent.IN_SCOPE

    # ── Answer Generation ─────────────────────────────────────────────────────

    def generate_answer(self, retrieval_result: RetrievalResult) -> str:
        """Generate a grounded answer from retrieved context using Groq."""
        if not retrieval_result.has_context:
            return (
                "I'm sorry, I couldn't find relevant information in our knowledge base "
                "to answer your question accurately. Please contact our support team directly:\n\n"
                "📧 support@shopease.com\n"
                "📞 1800-123-4567 (Mon–Sat, 9 AM – 9 PM)"
            )

        context = "\n\n---\n\n".join(c.page_content for c in retrieval_result.chunks)
        user_message = ANSWER_PROMPT_TEMPLATE.format(
            context=context,
            query=retrieval_result.query,
        )

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=config.MAX_TOKENS,
                temperature=config.TEMPERATURE,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
                ],
            )
            answer = response.choices[0].message.content.strip()
            logger.info("Answer generated (%d chars).", len(answer))
            return answer

        except Exception as exc:
            logger.error("Groq API error: %s", exc)
            return (
                "I'm experiencing a technical issue right now. "
                "Please try again in a moment or contact our support team at "
                "support@shopease.com or call 1800-123-4567."
            )

    # ── Out-of-scope ──────────────────────────────────────────────────────────

    @staticmethod
    def out_of_scope_response() -> str:
        return (
            "I'm a customer support assistant for ShopEase e-commerce platform. "
            "Your question seems to be outside my area of expertise. "
            "I can help you with:\n"
            "- 📦 Orders & tracking\n"
            "- 🚚 Shipping & delivery\n"
            "- 🔄 Returns & refunds\n"
            "- 💳 Payments & billing\n"
            "- 👤 Account management\n\n"
            "Please ask me anything related to these topics!"
        )
