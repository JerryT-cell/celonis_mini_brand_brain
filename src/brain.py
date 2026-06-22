from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from src.config import Settings, get_settings
from src.models import get_openai_chat_model, get_openai_rewrite_model
from src.prompts import BRAND_PROMPT, NO_MATERIAL_MESSAGE, REWRITE_PROMPT, format_context
from src.validator import Severity, ValidationResult, validate_answer
from src.vector_store import BrandVectorStore

logger = logging.getLogger(__name__)

# Number of prior exchanges (user + assistant turns) carried into a follow-up.
# Recent context keeps the conversation coherent without letting it crowd out
# the freshly retrieved, grounded material.
_HISTORY_TURNS = 3


def _to_messages(
    history: list[dict] | None,
    *,
    limit: int | None = None,
    drop_trailing_user: bool = False,
) -> list[BaseMessage]:
    """Convert ``{"role", "content"}`` dicts into LangChain chat messages.

    ``limit`` keeps only the most recent N messages (``None`` = all).
    ``drop_trailing_user`` removes a trailing user turn, used when the caller
    may have passed the full transcript including the current question so it
    isn't duplicated by the prompt template.
    """
    if not history:
        return []

    turns = history if limit is None else history[-limit:]
    messages: list[BaseMessage] = []
    for turn in turns:
        content = turn.get("content", "")
        if turn.get("role") == "assistant":
            messages.append(AIMessage(content=content))
        else:
            messages.append(HumanMessage(content=content))

    if drop_trailing_user and messages and isinstance(messages[-1], HumanMessage):
        messages.pop()

    return messages


class BrandBrain:
    """End-to-end Brand Brain query engine."""

    def __init__(self, config: Settings | None = None):
        self.config = config or get_settings()
        self.store = BrandVectorStore(self.config)
        self.llm = get_openai_chat_model(self.config)
        self.rewrite_llm = get_openai_rewrite_model(self.config)
        # LCEL generation chain: governed prompt -> OpenAI chat -> plain text.
        self.chain = BRAND_PROMPT | self.llm | StrOutputParser()
        # LCEL rewrite chain: rewrite prompt -> small OpenAI model -> plain text.
        self.rewrite_chain = REWRITE_PROMPT | self.rewrite_llm | StrOutputParser()

    def rewrite_query(self, question: str, history: list[dict] | None = None) -> str:
        """Rewrite a follow-up into a self-contained query for retrieval.

        Both sides of the conversation are passed to the model, since users
        frequently reference content that only appeared in the assistant's
        previous answers. With no history, the question is returned unchanged.
        """
        history_messages = _to_messages(history)
        if not history_messages:
            return question

        rewritten = self.rewrite_chain.invoke(
            {"question": question, "history": history_messages}
        ).strip()

        if rewritten:
            logger.info("Rewrote query: %r -> %r", question, rewritten)
            return rewritten
        return question

    def ingest(self) -> int:
        """Load all brand documents into the vector store. Returns chunk count."""
        from src.ingest import load_documents

        documents = load_documents(self.config)
        return self.store.add_documents(documents)

    def query(
        self,
        question: str,
        history: list[dict] | None = None,
        top_k: int | None = None,
    ) -> dict:
        """Answer a brand question with grounded, cited generation.

        ``history`` is an optional list of prior ``{"role", "content"}`` turns
        used to keep follow-up questions coherent. Crucially, retrieval is
        always re-run against the *current* question only — conversation
        context never replaces the grounding material.
        """
        self.config.require_api_key()

        # Step 1: Rewrite the (possibly context-dependent) question into a
        # self-contained query for retrieval.
        search_query = self.rewrite_query(question, history=history)

        # Step 2: Retrieve relevant chunks (with relevance scores). Fresh every
        # turn — keyed on the rewritten query, not the raw conversation.
        results = self.store.search(search_query, top_k=top_k)

        # If nothing is relevant enough, decline rather than answer from
        # irrelevant material — the one case where no answer is returned.
        if not results or results[0][1] < self.config.min_relevance:
            return {
                "question": question,
                "search_query": search_query,
                "answer": NO_MATERIAL_MESSAGE,
                "sources_used": [],
                "model": self.config.chat_model,
                "chunks_retrieved": 0,
                "no_material": True,
                "validation": ValidationResult(status=Severity.CLEAN),
            }

        documents: list[Document] = [doc for doc, _ in results]

        # Step 3: Generate the answer from the ORIGINAL question + retrieved
        # chunks, carrying recent history for conversational continuity.
        context = format_context(documents)
        answer = self.chain.invoke(
            {
                "context": context,
                "question": question,
                "history": _to_messages(
                    history, limit=_HISTORY_TURNS * 2, drop_trailing_user=True
                ),
            }
        )

        # Step 4: Validate the answer against the Brand Constitution. The answer
        # is always returned; violations are attached as warnings.
        validation = validate_answer(answer)

        # Step 5: Return the answer alongside retrieval + compliance metadata.
        return {
            "question": question,
            "search_query": search_query,
            "answer": answer,
            "sources_used": [
                {
                    "source_doc": doc.metadata["source_doc"],
                    "section": doc.metadata["section"],
                    "relevance": max(0.0, min(1.0, score)),
                    "text_preview": doc.page_content[:200],
                }
                for doc, score in results
            ],
            "model": self.config.chat_model,
            "chunks_retrieved": len(documents),
            "no_material": False,
            "validation": validation,
        }

    def get_status(self) -> dict:
        """Return system status for health checks and the UI sidebar."""
        stats = self.store.stats()
        return {
            "status": "ready" if stats["total_chunks"] > 0 else "needs_ingestion",
            "total_chunks": stats["total_chunks"],
            "embedding_model": stats["embedding_model"],
            "chat_model": self.config.chat_model,
            "docs_dir": str(self.config.docs_dir),
        }


def _demo() -> None:
    """Ingest if needed and run a few representative test queries."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    brain = BrandBrain()

    if brain.get_status()["status"] == "needs_ingestion":
        print("Ingesting brand documents...")
        brain.ingest()

    test_questions = [
        "How should I describe Celonis to a healthcare CIO?",
        "What are the approved Celonis brand colors?",
        "Can I say Celonis is the best process mining tool?",
        "What is the Celonis elevator pitch?",
        "Can I mention SAP Signavio as a competitor in a blog post?",
    ]

    for question in test_questions:
        print(f"\n{'=' * 60}\nQ: {question}\n{'=' * 60}")
        result = brain.query(question)
        print(result["answer"])
        print(f"\n[Retrieved {result['chunks_retrieved']} chunks]")


if __name__ == "__main__":
    _demo()
