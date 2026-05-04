"""SingleStore hybrid search — combines vector similarity with full-text search.

SingleStore supports both vector indexes and full-text indexes in the same table,
making it ideal for hybrid search where you want the best of both worlds:
  - Vector search: semantic similarity (understands meaning)
  - Full-text search: keyword matching (exact terms, names, codes)

The hybrid approach typically outperforms either method alone.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings

from app.config import settings

logger = logging.getLogger(__name__)


class SingleStoreHybridSearch:
    """Hybrid search using SingleStore's vector + full-text capabilities."""

    def __init__(self, embeddings: Embeddings, table_name: str = "documents_hybrid") -> None:
        self.embeddings = embeddings
        self.table_name = table_name
        self._conn = None

    def _get_connection(self):
        """Lazy connection to SingleStore."""
        if self._conn is None:
            try:
                import singlestoredb as s2

                self._conn = s2.connect(
                    host=settings.singlestore_host,
                    port=settings.singlestore_port,
                    user=settings.singlestore_user,
                    password=settings.singlestore_password,
                    database=settings.singlestore_db,
                )
            except ImportError:
                raise RuntimeError("singlestoredb package not installed")
            except Exception as e:
                raise RuntimeError(f"Failed to connect to SingleStore: {e}")
        return self._conn

    def create_table(self) -> None:
        """Create the hybrid search table with vector and full-text indexes."""
        conn = self._get_connection()
        # Determine vector dimension
        test_vec = self.embeddings.embed_query("test")
        dim = len(test_vec)

        sql = f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            id BIGINT AUTO_INCREMENT PRIMARY KEY,
            document_id VARCHAR(128),
            chunk_index INT,
            title VARCHAR(512),
            source VARCHAR(1024),
            content LONGTEXT,
            embedding VECTOR({dim}) NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FULLTEXT KEY ft_content (content),
            VECTOR INDEX vec_idx (embedding) INDEX_OPTIONS '{{"metric_type": "COSINE"}}'
        );
        """
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        logger.info("SingleStore table '%s' ready (dim=%d)", self.table_name, dim)

    def insert_chunks(
        self,
        chunks: list[str],
        document_id: str,
        title: str = "",
        source: str = "",
    ) -> int:
        """Embed and insert chunks into SingleStore."""
        conn = self._get_connection()
        vectors = self.embeddings.embed_documents(chunks)

        sql = f"""
        INSERT INTO {self.table_name}
            (document_id, chunk_index, title, source, content, embedding)
        VALUES (%s, %s, %s, %s, %s, JSON_ARRAY_PACK(%s))
        """
        with conn.cursor() as cur:
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
                vec_json = json.dumps(vec)
                cur.execute(sql, (document_id, idx, title, source, chunk, vec_json))
        conn.commit()
        logger.info("Inserted %d chunks into SingleStore for doc %s", len(chunks), document_id)
        return len(chunks)

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        vector_weight: float = 0.7,
        text_weight: float = 0.3,
    ) -> list[LCDocument]:
        """Perform hybrid search combining vector similarity and full-text matching.

        Args:
            query: Search query.
            top_k: Number of results.
            vector_weight: Weight for vector similarity score (0-1).
            text_weight: Weight for full-text match score (0-1).

        Returns:
            List of LangChain Documents ranked by combined score.
        """
        conn = self._get_connection()
        query_vec = self.embeddings.embed_query(query)
        vec_json = json.dumps(query_vec)

        # Hybrid query: combine DOT_PRODUCT similarity with MATCH relevance
        sql = f"""
        SELECT
            content,
            title,
            source,
            document_id,
            chunk_index,
            (
                {vector_weight} * (1 - DOT_PRODUCT(embedding, JSON_ARRAY_PACK(%s)))
                + {text_weight} * MATCH(content) AGAINST(%s)
            ) AS hybrid_score
        FROM {self.table_name}
        WHERE MATCH(content) AGAINST(%s) OR TRUE
        ORDER BY hybrid_score DESC
        LIMIT %s
        """

        with conn.cursor() as cur:
            cur.execute(sql, (vec_json, query, query, top_k))
            rows = cur.fetchall()

        docs: list[LCDocument] = []
        for row in rows:
            docs.append(
                LCDocument(
                    page_content=row[0],
                    metadata={
                        "title": row[1],
                        "source": row[2],
                        "document_id": row[3],
                        "chunk_index": row[4],
                        "hybrid_score": row[5],
                    },
                )
            )
        return docs

    def close(self) -> None:
        """Close the SingleStore connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
