"""Qdrant vector store — document ingestion and similarity search."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Document, DocumentChunk

logger = logging.getLogger(__name__)


class QdrantStore:
    """Manages the Qdrant collection for document embeddings."""

    def __init__(self, embeddings: Embeddings) -> None:
        self.embeddings = embeddings
        self.client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key or None,
            check_compatibility=False,
        )
        self.collection = settings.qdrant_collection
        self._ensure_collection()

    # ── Collection management ─────────────────────────────────
    def _ensure_collection(self) -> None:
        """Create the collection if it doesn't exist."""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection not in collections:
            # Determine vector size from a test embedding
            test_vec = self.embeddings.embed_query("test")
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=len(test_vec), distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection '%s' (dim=%d)", self.collection, len(test_vec))

    # ── Ingest ────────────────────────────────────────────────
    def ingest_document(
        self,
        db: Session,
        title: str,
        content: str,
        source: str | None = None,
        doc_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Document:
        """Split a document into chunks, embed them, store in Qdrant + PostgreSQL."""
        # 1. Save the parent document in PostgreSQL
        doc = Document(
            title=title,
            source=source or "",
            content=content,
            doc_type=doc_type or "text",
            metadata_json=json.dumps(metadata) if metadata else None,
        )
        db.add(doc)
        db.flush()

        # 2. Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_text(content)

        # 3. Embed all chunks in one batch
        vectors = self.embeddings.embed_documents(chunks)

        # 4. Build Qdrant points and PostgreSQL chunk rows
        points: list[PointStruct] = []
        for idx, (chunk_text, vector) in enumerate(zip(chunks, vectors)):
            point_id = str(uuid.uuid4())
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "document_id": str(doc.id),
                        "chunk_index": idx,
                        "text": chunk_text,
                        "title": title,
                        "source": source or "",
                    },
                )
            )
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=idx,
                    content=chunk_text,
                    qdrant_point_id=point_id,
                )
            )

        # 5. Upsert into Qdrant
        self.client.upsert(collection_name=self.collection, points=points)
        db.commit()

        logger.info("Ingested '%s' — %d chunks stored", title, len(chunks))
        return doc

    # ── Search ────────────────────────────────────────────────
    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.3,
    ) -> list[LCDocument]:
        """Return the top-k most similar chunks as LangChain Documents."""
        query_vector = self.embeddings.embed_query(query)
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
        )
        docs: list[LCDocument] = []
        for hit in results:
            docs.append(
                LCDocument(
                    page_content=hit.payload.get("text", ""),
                    metadata={
                        "document_id": hit.payload.get("document_id"),
                        "chunk_index": hit.payload.get("chunk_index"),
                        "title": hit.payload.get("title"),
                        "source": hit.payload.get("source"),
                        "score": hit.score,
                    },
                )
            )
        return docs

    # ── Delete ────────────────────────────────────────────────
    def delete_document(self, db: Session, document_id: str) -> None:
        """Remove a document's vectors from Qdrant and rows from PostgreSQL."""
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            return
        point_ids = [c.qdrant_point_id for c in doc.chunks if c.qdrant_point_id]
        if point_ids:
            self.client.delete(collection_name=self.collection, points_selector=point_ids)
        db.delete(doc)
        db.commit()
        logger.info("Deleted document %s and %d vectors", document_id, len(point_ids))

    # ── Stats ─────────────────────────────────────────────────
    def collection_info(self) -> dict[str, Any]:
        """Return collection stats from Qdrant."""
        info = self.client.get_collection(self.collection)
        return {
            "name": self.collection,
            "vectors_count": getattr(info, "vectors_count", None) or info.points_count,
            "points_count": info.points_count,
            "status": info.status.value if hasattr(info.status, "value") else str(info.status),
        }
