#!/bin/bash
# =============================================================================
# AI Platform — One-shot setup script
# =============================================================================
set -e

echo "🚀 AI Platform Setup"
echo "===================="

# ── 1. Check prerequisites ───────────────────────────────────
echo ""
echo "📋 Checking prerequisites..."

if ! command -v docker &> /dev/null; then
    echo "❌ Docker not found. Install Docker Desktop first."
    exit 1
fi
echo "  ✅ Docker"

if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found."
    exit 1
fi
echo "  ✅ Python 3 ($(python3 --version))"

# ── 2. Start infrastructure ─────────────────────────────────
echo ""
echo "🐳 Starting infrastructure (PostgreSQL, Qdrant, Ollama)..."
docker compose up -d

echo "  ⏳ Waiting for services to be ready..."
sleep 5

# ── 3. Pull Ollama model (matched from AIPlanner: llama3) ───
echo ""
echo "🤖 Pulling Ollama model (llama3)..."
docker exec -it ai_ollama ollama pull llama3 || echo "  ⚠️  Could not pull llama3 — pull it manually later"

# ── 4. Python environment ────────────────────────────────────
echo ""
echo "🐍 Setting up Python environment..."

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "  ✅ Created virtual environment"
fi

source .venv/bin/activate
pip install --upgrade pip -q
pip install -e ".[dev]" -q
echo "  ✅ Dependencies installed"

# ── 5. Environment file ─────────────────────────────────────
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "  ✅ Created .env from .env.example"
else
    echo "  ℹ️  .env already exists — skipping"
fi

# ── 6. Initialize database ──────────────────────────────────
echo ""
echo "🗄️  Initializing database..."
python run.py init-db
echo "  ✅ Database tables created"

# ── 7. Done ──────────────────────────────────────────────────
echo ""
echo "============================================"
echo "✅ Setup complete!"
echo ""
echo "Start the server:"
echo "  source .venv/bin/activate"
echo "  python run.py serve"
echo ""
echo "Then open: http://localhost:8000/docs"
echo "============================================"
