"""FastAPI application entry point."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import settings
from app.db.models import init_db

# ── Configure logging ─────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Set LangSmith env vars (must be set before importing LangChain) ──
if settings.langchain_api_key and settings.langchain_tracing_v2:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
    os.environ["LANGCHAIN_ENDPOINT"] = settings.langchain_endpoint
    logger.info("LangSmith tracing enabled — project: %s", settings.langchain_project)
else:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    logger.info("LangSmith tracing disabled")


# ── Lifespan (replaces deprecated on_event) ──────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic."""
    logger.info("Initialising database tables...")
    try:
        init_db()
        logger.info("Database tables ready")
    except Exception as e:
        logger.warning("Could not initialise DB (will retry on first request): %s", e)

    logger.info(
        "AI Platform started — Ollama: %s, Model: %s",
        settings.ollama_base_url,
        settings.ollama_model,
    )
    yield
    logger.info("AI Platform shutting down")


# ── Create FastAPI app ────────────────────────────────────────
app = FastAPI(
    title="AI Platform",
    description=(
        "Multi-backend AI platform with RAG, LangGraph agents, "
        "Qdrant vector search, PostgreSQL, Ollama, HuggingFace, "
        "LangSmith observability, and RAGAS evaluation."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Include routes ────────────────────────────────────────────
app.include_router(router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "name": "AI Platform",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
