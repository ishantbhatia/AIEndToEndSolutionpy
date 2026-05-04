"""LangGraph agent — a stateful, multi-step reasoning agent with RAG tools.

This agent can:
  1. Search the vector store for relevant documents
  2. Summarise retrieved content
  3. Answer questions using retrieved context
  4. Decide when it has enough information to respond
"""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.embeddings.provider import get_embeddings
from app.llm.ollama_llm import get_chat_llm
from app.vectorstore.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)

# ── State ─────────────────────────────────────────────────────


class AgentState(TypedDict):
    """The state that flows through the graph."""

    messages: Annotated[list[BaseMessage], add_messages]
    context: str
    sources: list[dict[str, Any]]
    iteration: int


# ── Tools ─────────────────────────────────────────────────────

_store: QdrantStore | None = None


def _get_store() -> QdrantStore:
    global _store
    if _store is None:
        embeddings = get_embeddings()
        _store = QdrantStore(embeddings=embeddings)
    return _store


@tool
def search_knowledge_base(query: str, top_k: int = 5) -> str:
    """Search the knowledge base for documents relevant to the query.

    Args:
        query: The search query.
        top_k: Number of results to return (default 5).

    Returns:
        A formatted string of the most relevant document chunks.
    """
    store = _get_store()
    docs = store.similarity_search(query=query, top_k=top_k)
    if not docs:
        return "No relevant documents found in the knowledge base."

    parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        title = doc.metadata.get("title", "unknown")
        score = doc.metadata.get("score", 0)
        parts.append(f"[{i}] (source: {title}, relevance: {score:.2f})\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


@tool
def get_collection_stats() -> str:
    """Get statistics about the knowledge base vector collection.

    Returns:
        JSON string with collection stats.
    """
    store = _get_store()
    info = store.collection_info()
    return json.dumps(info, indent=2)


TOOLS = [search_knowledge_base, get_collection_stats]

# ── Graph nodes ───────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an intelligent AI assistant with access to a knowledge base. \
Use the search_knowledge_base tool to find relevant information before answering. \
If the knowledge base doesn't have relevant information, say so honestly. \
Always cite your sources. Be concise and accurate.

Guidelines:
- Search the knowledge base first before answering factual questions.
- If the first search doesn't yield good results, try rephrasing the query.
- Don't search more than 3 times for a single question.
- Provide clear, well-structured answers.
"""


def agent_node(state: AgentState) -> dict:
    """The main agent node — calls the LLM with tools bound."""
    llm = get_chat_llm()
    llm_with_tools = llm.bind_tools(TOOLS)

    messages = state["messages"]
    # Inject system prompt if not already present
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)

    response = llm_with_tools.invoke(messages)
    return {
        "messages": [response],
        "iteration": state.get("iteration", 0) + 1,
    }


def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Decide whether to call tools or end the conversation."""
    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM wants to call tools, route to the tool node
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        # Safety: don't loop forever
        if state.get("iteration", 0) >= 6:
            return "end"
        return "tools"

    return "end"


# ── Build the graph ───────────────────────────────────────────


def build_agent_graph() -> StateGraph:
    """Construct and compile the LangGraph agent."""
    tool_node = ToolNode(TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")

    return graph.compile()


# ── Convenience runner ────────────────────────────────────────


def run_agent(question: str) -> dict[str, Any]:
    """Run the agent graph with a user question and return the final answer."""
    graph = build_agent_graph()
    initial_state: AgentState = {
        "messages": [HumanMessage(content=question)],
        "context": "",
        "sources": [],
        "iteration": 0,
    }
    result = graph.invoke(initial_state)

    # Extract the final AI message
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage) and m.content]
    final_answer = ai_messages[-1].content if ai_messages else "No answer generated."

    return {
        "answer": final_answer,
        "iterations": result.get("iteration", 0),
        "message_count": len(result["messages"]),
    }
