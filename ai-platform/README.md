# AI Platform

A full-stack AI system combining multiple backends for retrieval-augmented generation (RAG), agent-based reasoning, hybrid search, evaluation, and custom model fine-tuning.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Server                         │
│                    /docs (Swagger UI)                       │
├──────────┬──────────┬──────────┬──────────┬────────────────┤
│   Chat   │  Ingest  │  Search  │ Evaluate │    Train       │
│  (RAG)   │  (Docs)  │ (Vector) │ (RAGAS)  │ (Fine-tune)   │
├──────────┴──────────┴──────────┴──────────┴────────────────┤
│                                                             │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────────┐  │
│  │  LangChain  │  │  LangGraph   │  │    LangSmith      │  │
│  │  RAG Chain  │  │  Agent Graph │  │  (Observability)  │  │
│  └──────┬──────┘  └──────┬───────┘  └───────────────────┘  │
│         │                │                                  │
│  ┌──────┴────────────────┴──────────────────────────────┐   │
│  │              Embedding Layer                          │   │
│  │   HuggingFace (local)  |  Ollama (API)               │   │
│  └──────┬───────────────────────────┬───────────────────┘   │
│         │                           │                       │
│  ┌──────┴──────┐  ┌────────────┐  ┌┴────────────────────┐  │
│  │   Qdrant    │  │ PostgreSQL │  │   SingleStore       │  │
│  │ (Vectors)   │  │  (SQL/Meta)│  │  (Hybrid Search)    │  │
│  └─────────────┘  └────────────┘  └─────────────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │           Ollama (Local LLM Runtime)                  │   │
│  │   llama3.1 | mistral | phi-3 | custom fine-tuned     │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| LLM Runtime | **Ollama** | Run models locally (llama3.1, mistral, phi-3) |
| Vector DB | **Qdrant** | Fast similarity search on embeddings |
| SQL DB | **PostgreSQL** | Documents, conversations, evaluation history |
| Embeddings | **HuggingFace** / Ollama | Generate text embeddings locally |
| Orchestration | **LangChain** + **LangGraph** | RAG chains and multi-step agent |
| Observability | **LangSmith** | Trace and debug LLM calls |
| Evaluation | **RAGAS** | Measure RAG quality (faithfulness, relevancy) |
| Hybrid Search | **SingleStore** | Combined vector + full-text search |
| Fine-tuning | **HuggingFace** + LoRA | Create your own mini model |
| API | **FastAPI** | REST API with Swagger docs |

## Quick Start

### 1. Start Infrastructure

```bash
cd ai-platform
docker compose up -d
```

This starts PostgreSQL, Qdrant, and Ollama.

### 2. Pull an Ollama Model

```bash
docker exec -it ai_ollama ollama pull llama3.1:8b
docker exec -it ai_ollama ollama pull nomic-embed-text
```

### 3. Install Python Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env with your settings (defaults work with docker-compose)
```

### 5. Initialize Database

```bash
python run.py init-db
```

### 6. Start the Server

```bash
python run.py serve
```

Open http://localhost:8000/docs for the Swagger UI.

## Usage

### Ingest Documents

```bash
# Ingest a file
python run.py ingest path/to/document.pdf

# Ingest a URL
python run.py ingest https://example.com/article

# Via API
curl -X POST http://localhost:8000/api/v1/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Your knowledge content here", "title": "My Document"}'
```

### Chat (RAG)

```bash
# Interactive CLI
python run.py chat

# With LangGraph agent
python run.py chat --agent

# Via API
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is machine learning?", "top_k": 5}'
```

### Search

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "neural networks", "top_k": 10}'
```

### Fine-Tune Your Own Mini Model

```bash
# 1. Generate training data from your ingested documents
python run.py generate-data --num-pairs 200

# 2. Fine-tune a small model
python run.py train --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --epochs 3

# 3. Use with Ollama
cd models/my-mini-model
ollama create my-mini-model -f Modelfile
ollama run my-mini-model
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/chat` | Ask a question (RAG or Agent) |
| POST | `/api/v1/ingest/text` | Ingest raw text |
| POST | `/api/v1/ingest/url` | Ingest from URL |
| POST | `/api/v1/ingest/file` | Upload and ingest a file |
| POST | `/api/v1/search` | Semantic search |
| POST | `/api/v1/evaluate` | Run RAGAS evaluation |
| GET | `/api/v1/evaluate/history` | View evaluation history |
| GET | `/api/v1/collection/stats` | Qdrant collection stats |
| GET | `/api/v1/health` | Health check all services |

## LangSmith Integration

Set your LangSmith API key in `.env` to get full observability:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_key_here
LANGCHAIN_PROJECT=ai-platform
```

Every LLM call, retrieval, and chain execution will be traced and visible in the LangSmith dashboard.

## Project Structure

```
ai-platform/
├── app/
│   ├── api/            # FastAPI routes and schemas
│   ├── chains/         # LangChain RAG chains
│   ├── db/             # PostgreSQL models (SQLAlchemy)
│   ├── embeddings/     # HuggingFace + Ollama embeddings
│   ├── evaluation/     # RAGAS evaluation pipeline
│   ├── graph/          # LangGraph agent
│   ├── hybrid/         # SingleStore hybrid search
│   ├── ingestion/      # Document loaders (PDF, web, text)
│   ├── llm/            # Ollama LLM wrappers
│   ├── training/       # Fine-tuning with LoRA
│   ├── config.py       # Centralised settings
│   └── main.py         # FastAPI app entry point
├── docker-compose.yml  # Infrastructure (PG, Qdrant, Ollama)
├── pyproject.toml      # Python dependencies
├── run.py              # CLI entry point
└── .env.example        # Configuration template
```
