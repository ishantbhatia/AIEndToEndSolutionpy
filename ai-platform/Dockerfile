FROM python:3.11-slim

WORKDIR /app

# System deps for psycopg2 and document parsing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8000/api/v1/health', timeout=5); assert r.status_code == 200"

# Run the server
CMD ["python", "run.py", "serve", "--host", "0.0.0.0", "--port", "8000", "--no-reload"]
