"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ── Chat / Query ──────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096, description="User question")
    top_k: int = Field(5, ge=1, le=20, description="Number of context chunks to retrieve")
    use_agent: bool = Field(False, description="Use the LangGraph agent instead of simple RAG")
    conversation_id: str | None = Field(None, description="Optional conversation ID for history")


class SourceInfo(BaseModel):
    title: str | None = None
    source: str | None = None
    score: float | None = None
    chunk_index: int | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceInfo] = []
    conversation_id: str | None = None
    evaluation: dict[str, Any] | None = None


# ── Document Ingestion ────────────────────────────────────────
class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw text to ingest")
    title: str = Field("Untitled", max_length=512)
    source: str | None = None
    metadata: dict[str, Any] | None = None


class IngestURLRequest(BaseModel):
    url: str = Field(..., description="URL to scrape and ingest")
    title: str | None = None
    metadata: dict[str, Any] | None = None


class IngestResponse(BaseModel):
    document_id: str
    title: str
    doc_type: str
    content_length: int
    chunk_count: int


# ── Search ────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2048)
    top_k: int = Field(5, ge=1, le=50)


class SearchResult(BaseModel):
    content: str
    title: str | None = None
    source: str | None = None
    score: float | None = None


class SearchResponse(BaseModel):
    results: list[SearchResult]
    total: int


# ── Evaluation ────────────────────────────────────────────────
class EvalRequest(BaseModel):
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str | None = None


class EvalResponse(BaseModel):
    status: str
    scores: dict[str, float | None] | None = None
    message: str | None = None


# ── Health ────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    services: dict[str, str]


# ── Document Listing ──────────────────────────────────────────
class DocumentInfo(BaseModel):
    id: str
    title: str
    source: str | None = None
    doc_type: str | None = None
    chunk_count: int = 0
    created_at: str | None = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total: int


# ── Conversation Listing ─────────────────────────────────────
class MessageInfo(BaseModel):
    id: str
    role: str
    content: str
    created_at: str | None = None


class ConversationInfo(BaseModel):
    id: str
    title: str | None = None
    message_count: int = 0
    created_at: str | None = None


class ConversationListResponse(BaseModel):
    conversations: list[ConversationInfo]
    total: int


class ConversationDetailResponse(BaseModel):
    id: str
    title: str | None = None
    messages: list[MessageInfo] = []
