"""Embedding provider — HuggingFace sentence-transformers (runs locally, no API needed)."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Return a cached HuggingFace embedding model instance.

    Runs entirely locally using sentence-transformers.
    Model: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions, fast, good quality).
    """
    return HuggingFaceEmbeddings(
        model_name=settings.huggingface_embedding_model,
        model_kwargs={"device": "cpu"},  # change to "cuda" if GPU available
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )
