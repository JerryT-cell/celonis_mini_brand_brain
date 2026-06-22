"""
Document ingestion & chunking.

Loads the brand markdown documents and turns them into LangChain
:class:`~langchain_core.documents.Document` objects, each carrying source
metadata (document title, section heading, chunk id). Headings are preserved
so retrieved chunks can be cited precisely, and oversized sections are split
with a recursive character splitter that respects the configured chunk size
and overlap.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Minimum characters for a section to be worth indexing on its own.
_MIN_SECTION_CHARS = 20


def _extract_sections(markdown_text: str) -> list[dict]:
    """Split a markdown document into sections based on its heading hierarchy.

    Returns a list of ``{"heading": "A > B > C", "content": "..."}`` dicts
    where the heading reflects the full nesting path of the section.
    """
    lines = markdown_text.split("\n")
    sections: list[dict] = []
    current = {"heading": "Introduction", "lines": []}
    heading_stack: list[tuple[int, str]] = []

    def flush() -> None:
        content = "\n".join(current["lines"]).strip()
        if content and len(content) > _MIN_SECTION_CHARS:
            sections.append({"heading": current["heading"], "content": content})

    for line in lines:
        match = re.match(r"^(#{1,4})\s+(.+)", line)
        if match:
            flush()
            level = len(match.group(1))
            heading_text = match.group(2).strip().strip("*")

            # Maintain the heading hierarchy (pop siblings/children, push self).
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))

            full_heading = " > ".join(text for _, text in heading_stack)
            current = {"heading": full_heading, "lines": []}
        else:
            current["lines"].append(line)

    flush()
    return sections


def chunk_document(filepath: Path, config: Settings | None = None) -> list[Document]:
    """Load a single markdown file and split it into LangChain Documents."""
    config = config or get_settings()
    filepath = Path(filepath)
    text = filepath.read_text(encoding="utf-8")

    # Document title comes from the first H1 heading, falling back to filename.
    title_match = re.match(r"^#\s+(.+)", text)
    doc_title = title_match.group(1).strip() if title_match else filepath.name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents: list[Document] = []
    for section_index, section in enumerate(_extract_sections(text)):
        pieces = splitter.split_text(section["content"])
        for piece_index, piece in enumerate(pieces):
            chunk_id = f"{filepath.name}::{section_index}::{piece_index}"
            documents.append(
                Document(
                    page_content=piece.strip(),
                    metadata={
                        "source_doc": doc_title,
                        "section": section["heading"],
                        "chunk_id": chunk_id,
                        "source_file": filepath.name,
                    },
                )
            )

    return documents


def load_documents(config: Settings | None = None) -> list[Document]:
    """Load and chunk every markdown file in the configured docs directory."""
    config = config or get_settings()
    docs_dir = Path(config.docs_dir)
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    all_docs: list[Document] = []
    for filepath in sorted(docs_dir.glob("*.md")):
        chunks = chunk_document(filepath, config)
        all_docs.extend(chunks)
        logger.info("Loaded %s: %d chunks", filepath.name, len(chunks))

    logger.info("Total: %d chunks from %s", len(all_docs), docs_dir)
    return all_docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    docs = load_documents()
    for doc in docs[:5]:
        print(f"\n--- {doc.metadata['source_doc']} | {doc.metadata['section']} ---")
        print(doc.page_content[:200] + "...")
