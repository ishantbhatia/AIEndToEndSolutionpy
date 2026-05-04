"""API routes — chat, ingest, search, evaluate, health."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDetailResponse,
    ConversationInfo,
    ConversationListResponse,
    DocumentInfo,
    DocumentListResponse,
    EvalRequest,
    EvalResponse,
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    IngestURLRequest,
    MessageInfo,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SourceInfo,
)
from app.chains.rag_chain import query_rag
from app.config import settings
from app.db.models import Conversation, Document, Message, get_db
from app.embeddings.provider import get_embeddings
from app.evaluation.ragas_eval import evaluate_rag_response, get_evaluation_history
from app.graph.agent import run_agent
from app.ingestion.loader import ingest_text, ingest_url
from app.vectorstore.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Chat / Query ──────────────────────────────────────────────
@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(req: ChatRequest, db: Session = Depends(get_db)):
    """Ask a question — uses RAG or the LangGraph agent."""
    try:
        # Create or fetch conversation
        if req.conversation_id:
            conv = db.query(Conversation).filter(Conversation.id == req.conversation_id).first()
            if not conv:
                raise HTTPException(status_code=404, detail="Conversation not found")
        else:
            conv = Conversation(title=req.question[:100])
            db.add(conv)
            db.flush()

        # Save user message
        db.add(Message(conversation_id=conv.id, role="user", content=req.question))

        # Generate answer
        if req.use_agent:
            result = run_agent(req.question)
            answer = result["answer"]
            sources: list[SourceInfo] = []
        else:
            result = query_rag(question=req.question, top_k=req.top_k)
            answer = result["answer"]
            sources = [SourceInfo(**s) for s in result.get("sources", [])]

        # Save assistant message
        db.add(Message(conversation_id=conv.id, role="assistant", content=answer))
        db.commit()

        # Optional RAGAS evaluation
        evaluation = None
        if settings.ragas_enabled and not req.use_agent:
            contexts = [s.source or "" for s in sources if s.source]
            if contexts:
                evaluation = evaluate_rag_response(
                    db=db,
                    question=req.question,
                    answer=answer,
                    contexts=contexts,
                    conversation_id=str(conv.id),
                )

        return ChatResponse(
            answer=answer,
            sources=sources,
            conversation_id=str(conv.id),
            evaluation=evaluation,
        )

    except Exception as e:
        logger.error("Chat error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Document Ingestion ────────────────────────────────────────
@router.post("/ingest/text", response_model=IngestResponse, tags=["Ingestion"])
def ingest_text_endpoint(req: IngestTextRequest, db: Session = Depends(get_db)):
    """Ingest raw text into the knowledge base."""
    try:
        result = ingest_text(
            db=db, text=req.text, title=req.title, source=req.source, metadata=req.metadata
        )
        return IngestResponse(**result)
    except Exception as e:
        logger.error("Ingest text error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/url", response_model=IngestResponse, tags=["Ingestion"])
def ingest_url_endpoint(req: IngestURLRequest, db: Session = Depends(get_db)):
    """Scrape a URL and ingest it into the knowledge base."""
    try:
        result = ingest_url(db=db, url=req.url, title=req.title, metadata=req.metadata)
        return IngestResponse(**result)
    except Exception as e:
        logger.error("Ingest URL error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/file", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_file_endpoint(
    file: UploadFile = File(...),
    title: str | None = None,
    db: Session = Depends(get_db),
):
    """Upload and ingest a file (PDF, TXT, MD)."""
    import tempfile
    from pathlib import Path

    from app.ingestion.loader import ingest_file

    try:
        # Save uploaded file to temp location
        suffix = Path(file.filename or "upload.txt").suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        result = ingest_file(db=db, file_path=tmp_path, title=title or file.filename)

        # Clean up temp file
        Path(tmp_path).unlink(missing_ok=True)

        return IngestResponse(**result)
    except Exception as e:
        logger.error("Ingest file error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Search ────────────────────────────────────────────────────
@router.post("/search", response_model=SearchResponse, tags=["Search"])
def search(req: SearchRequest):
    """Semantic search across the knowledge base."""
    try:
        embeddings = get_embeddings()
        store = QdrantStore(embeddings=embeddings)
        docs = store.similarity_search(query=req.query, top_k=req.top_k)

        results = [
            SearchResult(
                content=d.page_content,
                title=d.metadata.get("title"),
                source=d.metadata.get("source"),
                score=d.metadata.get("score"),
            )
            for d in docs
        ]
        return SearchResponse(results=results, total=len(results))
    except Exception as e:
        logger.error("Search error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Evaluation ────────────────────────────────────────────────
@router.post("/evaluate", response_model=EvalResponse, tags=["Evaluation"])
def evaluate(req: EvalRequest, db: Session = Depends(get_db)):
    """Run RAGAS evaluation on a question-answer pair."""
    try:
        result = evaluate_rag_response(
            db=db,
            question=req.question,
            answer=req.answer,
            contexts=req.contexts,
            ground_truth=req.ground_truth,
        )
        return EvalResponse(**result)
    except Exception as e:
        logger.error("Evaluation error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/evaluate/history", tags=["Evaluation"])
def evaluation_history(limit: int = 50, db: Session = Depends(get_db)):
    """Get recent evaluation results."""
    return get_evaluation_history(db=db, limit=limit)


# ── Collection Stats ──────────────────────────────────────────
@router.get("/collection/stats", tags=["Admin"])
def collection_stats():
    """Get Qdrant collection statistics."""
    try:
        embeddings = get_embeddings()
        store = QdrantStore(embeddings=embeddings)
        return store.collection_info()
    except Exception as e:
        logger.error("Collection stats error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Document Management ──────────────────────────────────────
@router.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
def list_documents(limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    """List all ingested documents."""
    total = db.query(Document).count()
    docs = (
        db.query(Document)
        .order_by(Document.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return DocumentListResponse(
        documents=[
            DocumentInfo(
                id=str(d.id),
                title=d.title,
                source=d.source,
                doc_type=d.doc_type,
                chunk_count=len(d.chunks),
                created_at=d.created_at.isoformat() if d.created_at else None,
            )
            for d in docs
        ],
        total=total,
    )


@router.delete("/documents/{document_id}", tags=["Documents"])
def delete_document(document_id: str, db: Session = Depends(get_db)):
    """Delete a document and its vectors from Qdrant."""
    try:
        embeddings = get_embeddings()
        store = QdrantStore(embeddings=embeddings)
        store.delete_document(db=db, document_id=document_id)
        return {"status": "deleted", "document_id": document_id}
    except Exception as e:
        logger.error("Delete document error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Conversation Management ──────────────────────────────────
@router.get("/conversations", response_model=ConversationListResponse, tags=["Conversations"])
def list_conversations(limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    """List all conversations."""
    total = db.query(Conversation).count()
    convs = (
        db.query(Conversation)
        .order_by(Conversation.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return ConversationListResponse(
        conversations=[
            ConversationInfo(
                id=str(c.id),
                title=c.title,
                message_count=len(c.messages),
                created_at=c.created_at.isoformat() if c.created_at else None,
            )
            for c in convs
        ],
        total=total,
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    tags=["Conversations"],
)
def get_conversation(conversation_id: str, db: Session = Depends(get_db)):
    """Get a conversation with all its messages."""
    conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return ConversationDetailResponse(
        id=str(conv.id),
        title=conv.title,
        messages=[
            MessageInfo(
                id=str(m.id),
                role=m.role,
                content=m.content,
                created_at=m.created_at.isoformat() if m.created_at else None,
            )
            for m in sorted(conv.messages, key=lambda m: m.created_at)
        ],
    )


@router.delete("/conversations/{conversation_id}", tags=["Conversations"])
def delete_conversation(conversation_id: str, db: Session = Depends(get_db)):
    """Delete a conversation and all its messages."""
    conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.delete(conv)
    db.commit()
    return {"status": "deleted", "conversation_id": conversation_id}


# ── Health Check ──────────────────────────────────────────────
@router.get("/health", response_model=HealthResponse, tags=["Admin"])
def health_check():
    """Check the health of all connected services."""
    services: dict[str, str] = {}

    # PostgreSQL
    try:
        from sqlalchemy import text

        from app.db.models import engine

        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        services["postgresql"] = "healthy"
    except Exception as e:
        services["postgresql"] = f"unhealthy: {e}"

    # Qdrant
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, check_compatibility=False)
        client.get_collections()
        services["qdrant"] = "healthy"
    except Exception as e:
        services["qdrant"] = f"unhealthy: {e}"

    # Ollama
    try:
        import httpx

        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5)
        services["ollama"] = "healthy" if resp.status_code == 200 else f"status {resp.status_code}"
    except Exception as e:
        services["ollama"] = f"unhealthy: {e}"

    overall = "healthy" if all("healthy" in v for v in services.values()) else "degraded"
    return HealthResponse(status=overall, services=services)
