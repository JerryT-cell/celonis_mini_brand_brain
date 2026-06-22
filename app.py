"""
Celonis Mini Brand Brain — Streamlit Demo

A multi-turn, RAG-powered brand knowledge assistant with citations and Brand
Constitution enforcement. Each user message triggers a fresh retrieval against
the brand knowledge base; recent conversation turns are carried as context so
follow-ups ("now make that shorter for a tweet") stay coherent without ever
replacing the grounding material.
"""

import streamlit as st

from src.brain import BrandBrain
from src.config import get_settings
from src.validator import Severity

# Page config
st.set_page_config(
    page_title="Celonis Brand Brain",
    page_icon="🧠",
    layout="wide",
)

# Custom styling
st.markdown(
    """
<style>
    .main-header { font-size: 2rem; font-weight: 700; margin-bottom: 0.5rem; }
    .sub-header { font-size: 1rem; color: #6B7280; margin-bottom: 1rem; }
    .source-card {
        background-color: #f8f9fa;
        border-left: 3px solid #00D47E;
        padding: 12px 16px;
        margin: 8px 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.85rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def init_brain():
    """Initialize the Brand Brain (cached across reruns)."""
    brain = BrandBrain()
    status = brain.get_status()
    if status["status"] == "needs_ingestion":
        brain.ingest()
    return brain


def render_validation(message: dict) -> None:
    """Render the three-tier Brand Constitution compliance banner."""
    if message.get("no_material"):
        return  # the answer text itself is the explanation

    validation = message.get("validation")
    if validation is None:
        return

    if validation.is_clean:
        st.caption("🟢 Compliant — no Brand Constitution issues detected.")
        return

    lines = []
    for v in validation.violations:
        icon = "🚫" if v.severity == Severity.BLOCKED else "⚠️"
        lines.append(f"{icon} **{v.rule_name}** — {v.message}")
        if v.matches:
            snippets = ", ".join(f"`{m}`" for m in v.matches)
            lines.append(f"&nbsp;&nbsp;&nbsp;&nbsp;Flagged content: {snippets}")
    body = "\n\n".join(lines)

    if validation.is_blocked:
        st.error(
            "🔴 **Blocked — not brand-compliant. Do not publish as-is.**\n\n" + body
        )
    else:
        st.warning("🟡 **Flagged — review before publishing.**\n\n" + body)


def render_sources(sources: list[dict]) -> None:
    """Render the retrieved sources for an assistant turn inside an expander."""
    if not sources:
        return
    with st.expander(f"📚 Sources retrieved ({len(sources)})"):
        for i, source in enumerate(sources, 1):
            relevance_pct = f"{source['relevance']:.0%}"
            st.markdown(
                f'<div class="source-card">'
                f'<strong>[Source {i}]</strong> {source["source_doc"]}<br/>'
                f'<em>{source["section"]}</em><br/>'
                f"Relevance: {relevance_pct}<br/>"
                f"<details><summary>Preview</summary>"
                f'<small>{source["text_preview"]}...</small>'
                f"</details></div>",
                unsafe_allow_html=True,
            )


def main():
    # Fail fast with a clear message if the OpenAI key is missing.
    settings = get_settings()
    if not settings.openai_api_key:
        st.error(
            "OPENAI_API_KEY is not set. Copy `.env.example` to `.env` and add your "
            "OpenAI API key, then restart the app."
        )
        st.stop()

    # Header
    st.markdown(
        '<div class="main-header">🧠 Celonis Mini Brand Brain</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">'
        "A governed knowledge system for brand-consistent AI content. "
        "Every answer is grounded in approved source material with citations."
        "</div>",
        unsafe_allow_html=True,
    )

    # Initialize
    brain = init_brain()
    status = brain.get_status()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar
    with st.sidebar:
        st.header("System Status")
        st.metric("Knowledge chunks", status["total_chunks"])
        st.metric("Status", "🟢 Ready" if status["status"] == "ready" else "🔴 Not Ready")
        st.caption(f"Chat model: `{status['chat_model']}`")
        st.caption(f"Embeddings: `{status['embedding_model']}`")

        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.header("Brand Constitution")
        st.markdown(
            """
        **Active rules:**
        1. ✅ Category sovereignty
        2. ✅ Capitalization standards
        3. ✅ No unsupported claims
        4. ✅ No competitor naming
        5. ✅ Customer reference control
        6. ✅ No ERP replacement claims
        7. ✅ Tone guardrails
        8. ✅ Refusal protocol
        """
        )

        st.divider()
        st.header("Example Questions")
        examples = [
            "How should I describe Celonis to a CIO?",
            "What are the Celonis brand colors?",
            "Can I call Celonis the best process mining tool?",
            "What is the 30-second elevator pitch?",
            "Can I mention SAP Signavio in a blog post?",
            "What tone should I use for social media?",
            "Is Celonis an ERP replacement?",
            "Who are approved customer references?",
        ]
        example_clicked = None
        for ex in examples:
            if st.button(ex, key=ex, use_container_width=True):
                example_clicked = ex

    # Replay the conversation so far.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_validation(message)
                render_sources(message.get("sources", []))

    # A new turn comes either from the chat box or an example button click.
    prompt = st.chat_input("Ask a brand question…") or example_clicked

    if prompt:
        # Show and record the user's message.
        with st.chat_message("user"):
            st.markdown(prompt)

        # Recent turns (everything before this one) become conversation context.
        history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Generate the grounded answer.
        with st.chat_message("assistant"):
            with st.spinner("Retrieving from brand knowledge base…"):
                result = brain.query(prompt, history=history)
            st.markdown(result["answer"])
            render_validation(result)
            render_sources(result["sources_used"])
            caption = (
                f"Model: `{result['model']}` · "
                f"{result['chunks_retrieved']} chunks retrieved"
            )
            # Show the rewritten search query when it differs from the question.
            if result.get("search_query") and result["search_query"] != prompt:
                caption += f" · 🔍 searched: _{result['search_query']}_"
            st.caption(caption)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources_used"],
                "validation": result.get("validation"),
                "no_material": result.get("no_material", False),
            }
        )


if __name__ == "__main__":
    main()
