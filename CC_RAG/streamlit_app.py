"""
streamlit_app.py — Streamlit web interface for the RAG Support Assistant (Groq version).
Run with: streamlit run streamlit_app.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from rag_support_assistant.service import RAGService

st.set_page_config(
    page_title="E-commerce Support Assistant",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { color: #1F4E79; font-size: 2rem; font-weight: bold; }
    .intent-badge { padding: 4px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: bold; }
    .stChatMessage { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────────────────
if "service" not in st.session_state:
    with st.spinner("🔄 Loading RAG service with Groq..."):
        try:
            st.session_state.service = RAGService()
            st.session_state.load_error = None
        except ValueError as e:
            st.session_state.service = None
            st.session_state.load_error = str(e)

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Show error if API key missing ─────────────────────────────────────────────
if st.session_state.get("load_error"):
    st.error(f"""
    ❌ **Configuration Error:** {st.session_state.load_error}

    **Fix:** Add your Groq API key to the `.env` file:
    ```
    GROQ_API_KEY=your_key_here
    ```
    Get your FREE key at: https://console.groq.com
    """)
    st.stop()

service: RAGService = st.session_state.service

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🛒 Support Assistant")
    st.caption("Powered by Groq + LLaMA3")
    st.markdown("---")

    # Stats
    col1, col2 = st.columns(2)
    with col1:
        st.metric("📄 Docs in KB", service.document_count)
    with col2:
        pending = service.get_pending_tickets()
        st.metric("🎫 Tickets", len(pending))

    st.markdown("---")

    # Model info
    from rag_support_assistant.config import config
    st.info(f"🤖 Model: `{config.LLM_MODEL}`\n\n⚡ Provider: **Groq** (Free)")

    st.markdown("---")

    # HITL Tickets
    st.subheader("🎫 HITL Tickets")
    if pending:
        st.warning(f"⚠️ {len(pending)} pending ticket(s)")
        for ticket in pending:
            with st.expander(f"🎫 Ticket {ticket.ticket_id}"):
                st.write(f"**Query:** {ticket.query}")
                st.write(f"**Reason:** {ticket.reason}")
                st.write(f"**Created:** {ticket.created_at[:19]}")
                human_resp = st.text_area(
                    "Human Agent Response",
                    key=f"resp_{ticket.ticket_id}",
                    placeholder="Type your response here..."
                )
                if st.button("✅ Resolve Ticket", key=f"resolve_{ticket.ticket_id}"):
                    if human_resp.strip():
                        service.resolve_ticket(ticket.ticket_id, human_resp)
                        st.success(f"Ticket {ticket.ticket_id} resolved!")
                        st.rerun()
                    else:
                        st.error("Please enter a response before resolving.")
    else:
        st.success("✅ No pending tickets")

    st.markdown("---")

    # Sample queries
    st.subheader("💡 Try These Queries")
    sample_queries = [
        "What is your return policy?",
        "How long does shipping take?",
        "What payment methods do you accept?",
        "How do I track my order?",
        "I want to escalate to a supervisor",
        "Tell me about cricket",
    ]
    for q in sample_queries:
        if st.button(q, key=f"sample_{q}", use_container_width=True):
            st.session_state.prefill_query = q
            st.rerun()

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main Chat Area ────────────────────────────────────────────────────────────
st.title("🛒 E-commerce Customer Support")
st.markdown("Ask me anything about your **orders, shipping, returns, products, or account**.")

if service.document_count == 0:
    st.warning("""
    ⚠️ **Knowledge base is empty!**

    Run this command first to load your PDF documents:
    ```bash
    python ingest.py
    ```
    Then refresh this page.
    """)

st.markdown("---")

# Display conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

# Handle prefill from sample query buttons
prefill = st.session_state.pop("prefill_query", None)

# Chat input
prompt = st.chat_input("Type your question here…") or prefill

if prompt:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get response
    with st.chat_message("assistant"):
        with st.spinner("⚡ Groq is thinking..."):
            response = service.ask(prompt)

        # Intent color
        intent_colors = {
            "in_scope":     "🟢",
            "escalate":     "🔴",
            "out_of_scope": "🟡",
        }
        badge = intent_colors.get(response.intent, "⚪")

        st.markdown(response.answer)

        # Metadata
        meta_parts = [
            f"{badge} Intent: **{response.intent}**",
            f"Score: `{response.top_score:.3f}`",
            f"Path: `{'→'.join(response.node_trace)}`",
            f"Model: `{config.LLM_MODEL}`",
        ]
        if response.ticket_id:
            meta_parts.append(f"🎫 Ticket: **{response.ticket_id}**")

        meta_str = "  |  ".join(meta_parts)
        st.caption(meta_str)

    st.session_state.messages.append({
        "role":    "assistant",
        "content": response.answer,
        "meta":    meta_str,
    })
