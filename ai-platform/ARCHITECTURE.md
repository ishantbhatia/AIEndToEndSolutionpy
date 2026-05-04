# AI Platform — Complete Architecture & Flow

## High-Level Architecture Diagram

```mermaid
flowchart TB
    subgraph CLIENT["🖥️ Client Layer"]
        USER["User / Frontend"]
    end

    subgraph API["🌐 FastAPI REST API (uvicorn)"]
        ROUTES["API Routes<br/>/api/v1/*"]
        SCHEMAS["Pydantic Schemas<br/>(Request/Response Validation)"]
        CORS["CORS Middleware"]
    end

    subgraph INGESTION["📥 Document Ingestion Pipeline"]
        LOADER["Document Loaders<br/>(PDF, TXT, MD, Web)"]
        SPLITTER["Text Splitter<br/>(RecursiveCharacterTextSplitter)"]
    end

    subgraph AI_CORE["🧠 AI Core"]
        RAG["RAG Chain<br/>(Retrieval-Augmented Generation)"]
        AGENT["LangGraph Agent<br/>(Stateful Multi-Step Reasoning)"]
        LLM["Ollama LLM<br/>(ChatOllama / OllamaLLM)"]
        EMBED["HuggingFace Embeddings<br/>(all-MiniLM-L6-v2)"]
    end

    subgraph SEARCH["🔍 Search Layer"]
        QDRANT_STORE["Qdrant Vector Store<br/>(Similarity Search)"]
        HYBRID["SingleStore Hybrid Search<br/>(Vector + Full-Text)"]
    end

    subgraph STORAGE["💾 Storage Layer"]
        POSTGRES[("PostgreSQL 16<br/>(Documents, Conversations,<br/>Evaluations)")]
        QDRANT_DB[("Qdrant<br/>(Vector Embeddings)")]
        SINGLESTORE[("SingleStore<br/>(Hybrid Index)")]
    end

    subgraph EVAL["📊 Evaluation & Observability"]
        RAGAS["RAGAS Evaluation<br/>(Faithfulness, Relevancy,<br/>Precision, Recall)"]
        LANGSMITH["LangSmith<br/>(Tracing & Monitoring)"]
    end

    subgraph TRAINING["🎓 Fine-Tuning Pipeline (Optional)"]
        DATA_PREP["Training Data Prep<br/>(Synthetic Q&A Generation)"]
        FINETUNE["LoRA Fine-Tuning<br/>(PEFT + TRL)"]
        EXPORT["Export to Ollama<br/>(Modelfile)"]
    end

    subgraph INFRA["🐳 Infrastructure (Docker Compose)"]
        DOCKER_PG["postgres:16-alpine"]
        DOCKER_QD["qdrant/qdrant:latest"]
        DOCKER_OL["ollama/ollama:latest"]
    end

    %% Client → API
    USER -->|"HTTP Requests"| ROUTES
    ROUTES --- SCHEMAS
    ROUTES --- CORS

    %% API → Ingestion
    ROUTES -->|"/ingest/file\n/ingest/url\n/ingest/text"| LOADER
    LOADER -->|"Raw Content"| SPLITTER
    SPLITTER -->|"Chunks"| QDRANT_STORE

    %% API → AI Core
    ROUTES -->|"/chat (RAG mode)"| RAG
    ROUTES -->|"/chat (Agent mode)"| AGENT
    ROUTES -->|"/search"| QDRANT_STORE
    ROUTES -->|"/evaluate"| RAGAS

    %% AI Core internals
    RAG -->|"Query"| QDRANT_STORE
    RAG -->|"Context + Question"| LLM
    AGENT -->|"Tool: search_knowledge_base"| QDRANT_STORE
    AGENT -->|"Reasoning"| LLM
    QDRANT_STORE -->|"Embed Query/Docs"| EMBED

    %% Search → Storage
    QDRANT_STORE -->|"Vectors"| QDRANT_DB
    QDRANT_STORE -->|"Metadata"| POSTGRES
    HYBRID -->|"Vectors + Full-Text"| SINGLESTORE

    %% Evaluation
    RAG -->|"Q&A + Contexts"| RAGAS
    RAGAS -->|"Scores"| POSTGRES
    LLM -.->|"Traces"| LANGSMITH

    %% Training
    DATA_PREP -->|"Q&A Pairs"| FINETUNE
    FINETUNE -->|"LoRA Adapter"| EXPORT
    EXPORT -.->|"Custom Model"| LLM

    %% Infrastructure
    DOCKER_PG -.-> POSTGRES
    DOCKER_QD -.-> QDRANT_DB
    DOCKER_OL -.-> LLM

    %% Styling
    classDef client fill:#e1f5fe,stroke:#0288d1
    classDef api fill:#fff3e0,stroke:#f57c00
    classDef ai fill:#f3e5f5,stroke:#7b1fa2
    classDef storage fill:#e8f5e9,stroke:#388e3c
    classDef eval fill:#fce4ec,stroke:#c62828
    classDef infra fill:#eceff1,stroke:#546e7a
    classDef training fill:#fff8e1,stroke:#f9a825

    class USER client
    class ROUTES,SCHEMAS,CORS api
    class RAG,AGENT,LLM,EMBED ai
    class POSTGRES,QDRANT_DB,SINGLESTORE storage
    class RAGAS,LANGSMITH eval
    class DOCKER_PG,DOCKER_QD,DOCKER_OL infra
    class DATA_PREP,FINETUNE,EXPORT training
```

---

## Request Flow — Step by Step

### 1. Chat (RAG Mode) — `/api/v1/chat`

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant PG as PostgreSQL
    participant EMB as HuggingFace Embeddings
    participant QD as Qdrant
    participant LLM as Ollama (llama3)
    participant RAGAS as RAGAS Eval
    participant LS as LangSmith

    U->>API: POST /chat {question, top_k}
    API->>PG: Create/fetch Conversation
    API->>PG: Save user Message

    Note over API: RAG Chain starts
    API->>EMB: Embed question → 384-dim vector
    EMB->>QD: Similarity search (top_k chunks)
    QD-->>API: Relevant document chunks
    API->>LLM: Prompt (system + context + question)
    LLM-->>API: Generated answer
    LLM-.>>LS: Trace logged

    API->>PG: Save assistant Message

    Note over API: Optional RAGAS evaluation
    API->>RAGAS: Evaluate (question, answer, contexts)
    RAGAS-->>PG: Store scores

    API-->>U: {answer, sources, evaluation}
```

### 2. Chat (Agent Mode) — `/api/v1/chat?use_agent=true`

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant AG as LangGraph Agent
    participant LLM as Ollama
    participant QD as Qdrant
    participant EMB as Embeddings

    U->>API: POST /chat {question, use_agent: true}

    Note over AG: StateGraph: agent → tools → agent → ...
    API->>AG: run_agent(question)
    AG->>LLM: System prompt + HumanMessage + bound tools
    LLM-->>AG: AIMessage with tool_calls

    loop Up to 6 iterations
        AG->>QD: search_knowledge_base(query)
        QD->>EMB: Embed query
        EMB-->>QD: Vector
        QD-->>AG: Relevant chunks
        AG->>LLM: Messages + ToolMessage (results)
        LLM-->>AG: Next action or final answer
    end

    AG-->>API: Final answer
    API-->>U: {answer, iterations, message_count}
```

### 3. Document Ingestion — `/api/v1/ingest/*`

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant LD as Document Loader
    participant SP as Text Splitter
    participant EMB as HuggingFace Embeddings
    participant QD as Qdrant
    participant PG as PostgreSQL

    U->>API: POST /ingest/file (PDF/TXT/MD)
    API->>LD: Load file (PyPDF / TextLoader / MarkdownLoader)
    LD-->>API: Raw content

    API->>PG: Save Document record
    API->>SP: RecursiveCharacterTextSplitter (1000 chars, 200 overlap)
    SP-->>API: Text chunks

    API->>EMB: Embed all chunks (batch, 384-dim)
    EMB-->>API: Vectors

    API->>QD: Upsert points (vector + payload)
    API->>PG: Save DocumentChunk records

    API-->>U: {document_id, chunk_count}
```

---

## Complete Technology Stack

### 🌐 Web & API Layer

| # | Library | Version | Why Used (≤10 words) |
|---|---------|---------|----------------------|
| 1 | **FastAPI** | ≥0.115 | Async REST API framework with auto-generated Swagger docs |
| 2 | **Uvicorn** | ≥0.32 | Lightning-fast ASGI server to run FastAPI in production |
| 3 | **Pydantic** | ≥2.0 | Validates all request and response data using type hints |
| 4 | **pydantic-settings** | ≥2.0 | Loads app configuration from environment variables and .env files |

### 🧠 AI / LangChain Ecosystem

| # | Library | Version | Why Used (≤10 words) |
|---|---------|---------|----------------------|
| 5 | **langchain** | ≥0.3 | Orchestrates chains connecting prompts, LLMs, and output parsers |
| 6 | **langchain-core** | ≥0.3 | Core abstractions for documents, messages, embeddings, and runnables |
| 7 | **langchain-community** | ≥0.3 | Community document loaders for PDF, text, markdown, web pages |
| 8 | **langchain-text-splitters** | ≥0.3 | Splits large documents into overlapping chunks before embedding |
| 9 | **langchain-ollama** | ≥0.2 | Connects LangChain to local Ollama LLM for chat/completion |
| 10 | **langchain-huggingface** | ≥0.1 | Runs HuggingFace embedding models locally through LangChain interface |
| 11 | **langchain-qdrant** | ≥0.2 | LangChain vector store adapter for Qdrant similarity search |
| 12 | **langchain-postgres** | ≥0.0.12 | PostgreSQL-backed chat message history storage for LangChain conversations |
| 13 | **LangGraph** | ≥0.2 | Builds stateful multi-step AI agents with tool-calling loops |
| 14 | **LangSmith** | ≥0.1 | Traces, monitors, and debugs every LLM call in production |

### 🤖 LLM & Embedding Models

| # | Library | Version | Why Used (≤10 words) |
|---|---------|---------|----------------------|
| 15 | **Ollama** (llama3) | latest | Runs large language models locally without cloud API costs |
| 16 | **sentence-transformers** | ≥3.0 | Generates 384-dim text embeddings locally using MiniLM model |
| 17 | **transformers** | ≥4.40 | Loads and configures HuggingFace models for fine-tuning pipeline |
| 18 | **huggingface-hub** | ≥0.25 | Downloads pre-trained models and tokenizers from HuggingFace repository |
| 19 | **torch** (PyTorch) | ≥2.0 | Deep learning backend powering embeddings, inference, and training |

### 💾 Databases & Storage

| # | Library | Version | Why Used (≤10 words) |
|---|---------|---------|----------------------|
| 20 | **PostgreSQL 16** | 16-alpine | Stores documents, conversations, chunks, and evaluation results persistently |
| 21 | **SQLAlchemy** | ≥2.0 | ORM for defining models and querying PostgreSQL with Python |
| 22 | **psycopg2-binary** | ≥2.9 | Low-level PostgreSQL driver enabling SQLAlchemy to connect to database |
| 23 | **Qdrant** | latest | Vector database for fast cosine similarity search on embeddings |
| 24 | **qdrant-client** | ≥1.12 | Python SDK to upsert, search, and manage Qdrant collections |
| 25 | **SingleStore** | latest | Hybrid database combining vector similarity and full-text keyword search |
| 26 | **singlestoredb** | ≥1.7 | Python driver to connect and query SingleStore hybrid search |

### 📊 Evaluation & Quality

| # | Library | Version | Why Used (≤10 words) |
|---|---------|---------|----------------------|
| 27 | **RAGAS** | ≥0.2 | Scores RAG quality: faithfulness, relevancy, precision, and recall |
| 28 | **datasets** | ≥3.0 | Creates structured evaluation datasets required by RAGAS framework input |

### 📄 Document Processing

| # | Library | Version | Why Used (≤10 words) |
|---|---------|---------|----------------------|
| 29 | **pypdf** | ≥5.0 | Extracts text content from uploaded PDF files for ingestion |
| 30 | **beautifulsoup4** | ≥4.12 | Parses HTML from scraped web pages during URL ingestion |
| 31 | **lxml** | ≥5.0 | Fast XML/HTML parsing engine used as backend by BeautifulSoup |
| 32 | **markdown** | ≥3.5 | Processes and parses markdown files during document ingestion pipeline |
| 33 | **unstructured** | ≥0.16 | General-purpose document parser handling diverse file formats automatically |
| 34 | **tiktoken** | ≥0.8 | Counts tokens to estimate chunk sizes matching LLM context limits |

### 🎓 Fine-Tuning (Optional)

| # | Library | Version | Why Used (≤10 words) |
|---|---------|---------|----------------------|
| 35 | **PEFT** | ≥0.13 | Adds LoRA adapters for memory-efficient model fine-tuning on GPU |
| 36 | **TRL** | ≥0.12 | SFTTrainer runs supervised fine-tuning loop on custom Q&A data |
| 37 | **bitsandbytes** | ≥0.44 | Enables 4-bit quantization so large models fit in GPU memory |
| 38 | **accelerate** | ≥1.0 | Handles multi-GPU distribution and mixed-precision training automatically |

### 🔧 Utilities

| # | Library | Version | Why Used (≤10 words) |
|---|---------|---------|----------------------|
| 39 | **httpx** | ≥0.27 | Async HTTP client for health checks and external API calls |
| 40 | **python-dotenv** | ≥1.0 | Reads .env file and loads variables into application environment |
| 41 | **python-multipart** | ≥0.0.12 | Handles multipart form-data for file upload endpoints in FastAPI |
| 42 | **pandas** | ≥2.2 | Converts RAGAS evaluation results into DataFrames for processing |
| 43 | **numpy** | ≥1.26 | Performs fast numerical operations on embedding vectors and arrays |

### 🐳 Infrastructure & DevOps

| # | Library/Tool | Version | Why Used (≤10 words) |
|---|-------------|---------|----------------------|
| 44 | **Docker** | — | Packages the app into a portable container using Python 3.11 |
| 45 | **Docker Compose** | v3.9 | Orchestrates PostgreSQL, Qdrant, and Ollama as one-command stack |
| 46 | **Ruff** | ≥0.7 | Blazing-fast Python linter replacing flake8, isort, and pycodestyle |
| 47 | **Black** | ≥24.0 | Opinionated code formatter ensuring consistent Python code style |
| 48 | **mypy** | ≥1.13 | Static type checker catching type errors before runtime execution |
| 49 | **pytest** | ≥8.0 | Runs unit and integration tests with fixtures and assertions |
| 50 | **pytest-asyncio** | ≥0.24 | Enables pytest to run async test functions for FastAPI endpoints |

---

## API Endpoints Summary

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Root — app info |
| `GET` | `/api/v1/health` | Health check (PG + Qdrant + Ollama) |
| `POST` | `/api/v1/chat` | Chat — RAG or Agent mode |
| `POST` | `/api/v1/ingest/text` | Ingest raw text |
| `POST` | `/api/v1/ingest/url` | Scrape & ingest a URL |
| `POST` | `/api/v1/ingest/file` | Upload & ingest a file |
| `POST` | `/api/v1/search` | Semantic similarity search |
| `POST` | `/api/v1/evaluate` | Run RAGAS evaluation |
| `GET` | `/api/v1/evaluate/history` | Evaluation history |
| `GET` | `/api/v1/documents` | List documents |
| `DELETE` | `/api/v1/documents/{id}` | Delete a document |
| `GET` | `/api/v1/conversations` | List conversations |
| `GET` | `/api/v1/conversations/{id}` | Get conversation detail |
| `DELETE` | `/api/v1/conversations/{id}` | Delete a conversation |
| `GET` | `/api/v1/collection/stats` | Qdrant collection stats |

---

## Database Schema (PostgreSQL)

```mermaid
erDiagram
    documents ||--o{ document_chunks : "has many"
    conversations ||--o{ messages : "has many"
    conversations ||--o{ evaluation_results : "has many"

    documents {
        uuid id PK
        varchar title
        varchar source
        text content
        varchar doc_type
        text metadata_json
        datetime created_at
    }

    document_chunks {
        uuid id PK
        uuid document_id FK
        int chunk_index
        text content
        varchar qdrant_point_id
        datetime created_at
    }

    conversations {
        uuid id PK
        varchar title
        datetime created_at
    }

    messages {
        uuid id PK
        uuid conversation_id FK
        varchar role
        text content
        datetime created_at
    }

    evaluation_results {
        uuid id PK
        uuid conversation_id FK
        text question
        text answer
        text contexts
        text ground_truth
        float faithfulness
        float answer_relevancy
        float context_precision
        float context_recall
        datetime created_at
    }
```
