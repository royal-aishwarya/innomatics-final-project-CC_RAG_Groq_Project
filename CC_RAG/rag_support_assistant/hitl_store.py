"""
hitl_store.py — Human-in-the-Loop (HITL) ticket persistence layer.

Tickets are stored as JSON on disk.  In a production system this would be
replaced by a database (PostgreSQL, DynamoDB, etc.) or a ticketing API
(Zendesk, Freshdesk).

Ticket lifecycle:
    PENDING  →  RESOLVED (human provides answer)
              →  CLOSED   (human dismisses without answer)
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from rag_support_assistant.config import config
from rag_support_assistant.logging_utils import get_logger

logger = get_logger(__name__)


class TicketStatus(str, Enum):
    PENDING  = "pending"
    RESOLVED = "resolved"
    CLOSED   = "closed"


@dataclass
class HITLTicket:
    """A single escalation ticket waiting for human review."""
    ticket_id:       str
    query:           str
    reason:          str                   # why it was escalated
    status:          TicketStatus = TicketStatus.PENDING
    human_response:  Optional[str] = None
    created_at:      str = field(default_factory=lambda: datetime.utcnow().isoformat())
    resolved_at:     Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "HITLTicket":
        data["status"] = TicketStatus(data.get("status", "pending"))
        return cls(**data)


class HITLStore:
    """
    File-backed store for HITL escalation tickets.

    Thread-safety: basic (file lock not implemented — sufficient for demo).
    """

    def __init__(self, store_path: str | None = None) -> None:
        self._path = store_path or config.HITL_STORE_PATH
        self._tickets: Dict[str, HITLTicket] = {}
        self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> None:
        if os.path.exists(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self._tickets = {k: HITLTicket.from_dict(v) for k, v in raw.items()}
                logger.info("Loaded %d ticket(s) from %s", len(self._tickets), self._path)
            except (json.JSONDecodeError, KeyError) as exc:
                logger.error("Failed to load HITL store: %s — starting fresh", exc)
                self._tickets = {}

    def _save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self._path)), exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump({k: v.to_dict() for k, v in self._tickets.items()}, f, indent=2)

    # ── Public API ────────────────────────────────────────────────────────────

    def create_ticket(self, query: str, reason: str) -> HITLTicket:
        """Create a new PENDING ticket and persist it."""
        ticket = HITLTicket(
            ticket_id=str(uuid.uuid4())[:8].upper(),
            query=query,
            reason=reason,
        )
        self._tickets[ticket.ticket_id] = ticket
        self._save()
        logger.info("HITL ticket created: %s  reason='%s'", ticket.ticket_id, reason)
        return ticket

    def resolve_ticket(self, ticket_id: str, human_response: str) -> Optional[HITLTicket]:
        """Mark a ticket as RESOLVED with the human's answer."""
        ticket = self._tickets.get(ticket_id)
        if not ticket:
            logger.warning("Ticket not found: %s", ticket_id)
            return None
        ticket.status          = TicketStatus.RESOLVED
        ticket.human_response  = human_response
        ticket.resolved_at     = datetime.utcnow().isoformat()
        self._save()
        logger.info("Ticket %s resolved.", ticket_id)
        return ticket

    def close_ticket(self, ticket_id: str) -> Optional[HITLTicket]:
        """Close a ticket without a response (e.g., spam/test query)."""
        ticket = self._tickets.get(ticket_id)
        if ticket:
            ticket.status     = TicketStatus.CLOSED
            ticket.resolved_at = datetime.utcnow().isoformat()
            self._save()
        return ticket

    def get_ticket(self, ticket_id: str) -> Optional[HITLTicket]:
        return self._tickets.get(ticket_id)

    def get_pending_tickets(self) -> List[HITLTicket]:
        return [t for t in self._tickets.values() if t.status == TicketStatus.PENDING]

    def all_tickets(self) -> List[HITLTicket]:
        return list(self._tickets.values())
