"""
Vector store.

A thin wrapper around LangChain's :class:`~langchain_chroma.Chroma` store.
It owns embedding + persistence of brand :class:`Document` chunks and exposes
similarity search with relevance scores so callers can surface how confident a
retrieval was. OpenAI embeddings are injected via the model factory, keeping
this module agnostic of the concrete embedding provider.
"""

from __future__ import annotations

import logging
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import Settings, get_settings
from src.models import get_openai_embeddings

logger = logging.getLogger(__name__)


def _collection_name_for(base: str, embedding_model: str) -> str:
    """Namespace a collection by its embedding model.

    A Chroma collection is locked to the dimensionality of whatever model first
    populated it (e.g. text-embedding-3-small=1536, -large=3072). Embedding the
    model name into the collection name means switching models transparently
    uses a separate collection — which triggers a clean re-ingest — instead of
    raising a dimension-mismatch error against the old vectors.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", embedding_model.lower()).strip("_")
    return f"{base}__{slug}"


class BrandVectorStore:
    """Manages embedding, persistence and retrieval of brand knowledge chunks."""

    def __init__(self, config: Settings | None = None):
        self.config = config or get_settings()
        self.embeddings = get_openai_embeddings(self.config)
        self.collection_name = _collection_name_for(
            self.config.collection_name, self.config.openai_embedding_model
        )
        self.store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.config.persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: list[Document]) -> int:
        """Embed and store a list of documents, replacing any existing data.

        Re-ingestion is idempotent: the collection is reset first so repeated
        runs don't accumulate stale or duplicate chunks.
        """
        if not documents:
            return 0

        self.reset()
        ids = [doc.metadata["chunk_id"] for doc in documents]
        self.store.add_documents(documents=documents, ids=ids)
        logger.info("Stored %d chunks in the vector store", len(documents))
        return len(documents)

    def search(self, question: str, top_k: int | None = None) -> list[tuple[Document, float]]:
        """Return the most relevant chunks with their relevance scores.

        Scores are normalised to ``[0, 1]`` (higher is more relevant).
        """
        top_k = top_k or self.config.top_k
        return self.store.similarity_search_with_relevance_scores(question, k=top_k)

    def reset(self) -> None:
        """Delete all documents currently in the collection."""
        existing = self.count()
        if existing:
            self.store.delete_collection()
            # Recreate an empty collection bound to the same embeddings.
            self.store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.config.persist_dir),
                collection_metadata={"hnsw:space": "cosine"},
            )
            logger.info("Cleared %d existing chunks", existing)

    def count(self) -> int:
        """Return the number of chunks currently stored."""
        return self.store._collection.count()

    def stats(self) -> dict:
        """Return basic stats about the vector store."""
        return {
            "total_chunks": self.count(),
            "collection_name": self.collection_name,
            "embedding_model": self.config.openai_embedding_model,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from src.ingest import load_documents

    store = BrandVectorStore()
    store.add_documents(load_documents())

    print("\n--- Query: 'What tone of voice should Celonis use?' ---")
    for doc, score in store.search("What tone of voice should Celonis use?"):
        print(f"\n[{doc.metadata['source_doc']} > {doc.metadata['section']}] (score: {score:.3f})")
        print(doc.page_content[:150] + "...")
