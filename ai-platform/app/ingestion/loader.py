"""Document loaders — support for PDF, text, markdown, and web pages."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document as LCDocument
from sqlalchemy.orm import Session

from app.embeddings.provider import get_embeddings
from app.vectorstore.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)


def _get_store() -> QdrantStore:
    embeddings = get_embeddings()
    return QdrantStore(embeddings=embeddings)


def ingest_file(
    db: Session,
    file_path: str,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a file (PDF, TXT, MD) and ingest it into the vector store.

    Args:
        db: Database session.
        file_path: Path to the file on disk.
        title: Optional title (defaults to filename).
        metadata: Optional extra metadata.

    Returns:
        Summary dict with document ID and chunk count.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = path.suffix.lower()
    title = title or path.stem

    # Choose the right loader
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
        doc_type = "pdf"
    elif suffix == ".md":
        loader = UnstructuredMarkdownLoader(str(path))
        doc_type = "markdown"
    else:
        loader = TextLoader(str(path), encoding="utf-8")
        doc_type = "text"

    pages: list[LCDocument] = loader.load()
    content = "\n\n".join(page.page_content for page in pages)

    store = _get_store()
    doc = store.ingest_document(
        db=db,
        title=title,
        content=content,
        source=str(path),
        doc_type=doc_type,
        metadata=metadata,
    )

    return {
        "document_id": str(doc.id),
        "title": title,
        "doc_type": doc_type,
        "content_length": len(content),
        "chunk_count": len(doc.chunks),
    }


def ingest_url(
    db: Session,
    url: str,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scrape a web page and ingest it into the vector store."""
    loader = WebBaseLoader(url)
    pages = loader.load()
    content = "\n\n".join(page.page_content for page in pages)
    title = title or url

    store = _get_store()
    doc = store.ingest_document(
        db=db,
        title=title,
        content=content,
        source=url,
        doc_type="web",
        metadata=metadata,
    )

    return {
        "document_id": str(doc.id),
        "title": title,
        "doc_type": "web",
        "content_length": len(content),
        "chunk_count": len(doc.chunks),
    }


def ingest_text(
    db: Session,
    text: str,
    title: str = "Untitled",
    source: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ingest raw text directly into the vector store."""
    store = _get_store()
    doc = store.ingest_document(
        db=db,
        title=title,
        content=text,
        source=source,
        doc_type="text",
        metadata=metadata,
    )

    return {
        "document_id": str(doc.id),
        "title": title,
        "doc_type": "text",
        "content_length": len(text),
        "chunk_count": len(doc.chunks),
    }
