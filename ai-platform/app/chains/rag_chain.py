"""RAG chain — retrieval-augmented generation using Qdrant + Ollama."""

from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from app.embeddings.provider import get_embeddings
from app.llm.ollama_llm import get_chat_llm
from app.vectorstore.qdrant_store import QdrantStore

# ── Prompt ────────────────────────────────────────────────────
RAG_SYSTEM = """\
You are a helpful AI assistant. Answer the user's question using ONLY the \
provided context. If the context does not contain enough information, say so \
honestly. Always cite which part of the context you used.

Context:
{context}
"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM),
        ("human", "{question}"),
    ]
)


def _format_docs(docs: list) -> str:
    """Join retrieved documents into a single context string."""
    parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("title", "unknown")
        parts.append(f"[{i}] (source: {source})\n{doc.page_content}")
    return "\n\n".join(parts)


def build_rag_chain(top_k: int = 5):
    """Build and return a LangChain RAG chain.

    Flow: question → retrieve → format → LLM → answer
    """
    embeddings = get_embeddings()
    store = QdrantStore(embeddings=embeddings)
    llm = get_chat_llm()

    def retrieve(question: str):
        return store.similarity_search(query=question, top_k=top_k)

    chain = (
        {
            "context": lambda x: _format_docs(retrieve(x["question"])),
            "question": RunnablePassthrough() | (lambda x: x["question"]),
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain


def query_rag(question: str, top_k: int = 5) -> dict:
    """Convenience function: run the RAG chain and return answer + sources."""
    embeddings = get_embeddings()
    store = QdrantStore(embeddings=embeddings)
    llm = get_chat_llm()

    # Retrieve
    docs = store.similarity_search(query=question, top_k=top_k)
    context = _format_docs(docs)

    # Generate
    messages = RAG_PROMPT.format_messages(context=context, question=question)
    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "sources": [
            {
                "title": d.metadata.get("title"),
                "source": d.metadata.get("source"),
                "score": d.metadata.get("score"),
                "chunk_index": d.metadata.get("chunk_index"),
            }
            for d in docs
        ],
        "context_used": context,
    }
