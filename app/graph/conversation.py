from __future__ import annotations

import re

from functools import lru_cache
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.graph.persistence import get_checkpointer
from app.graph.workflow import run_graph_pipeline
from app.rag_pipeline import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CANDIDATE_K,
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_RANK_CONSTANT,
    DEFAULT_TOP_K,
    MIN_RERANK_SCORE,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_HISTORY_MESSAGES = 8
MAX_HISTORY_CONTENT_CHARS = 600

CHAT_RECURSION_LIMIT = 8


# ============================================================
# GRAPH STATE
# ============================================================

class ConversationState(TypedDict, total=False):
    """State persisted between messages in one conversation."""

    query: str
    owner_id: str
    contextualized_query: str

    conversation_history: list[dict[str, str]]

    top_k: int
    candidate_k: int
    rank_constant: int
    batch_size: int
    max_context_chars: int
    min_rerank_score: float

    final_response: dict[str, Any]


# ============================================================
# HISTORY FORMATTING
# ============================================================

def _clean_historical_citations(content: str) -> str:
    """
    Remove old source identifiers from historical answers.

    Source IDs such as S1 and S2 are recreated for every
    retrieval operation. Old IDs must not be mistaken for
    current document citations.
    """

    return re.sub(
        r"\[\s*S\d+(?:\s*,\s*S\d+)*\s*\]",
        "",
        content,
        flags=re.IGNORECASE,
    ).strip()


def build_contextualized_query(
    query: str,
    conversation_history: list[dict[str, str]],
) -> str:
    """
    Combine a follow-up question with recent conversation context.

    Historical conversation helps interpret the question.
    It is not treated as document evidence.
    """

    query = query.strip()

    if not query:
        raise ValueError("Question cannot be empty.")

    if not conversation_history:
        return query

    recent_history = conversation_history[
        -MAX_HISTORY_MESSAGES:
    ]

    history_lines: list[str] = []

    for message in recent_history:
        role = message.get("role", "")
        content = message.get("content", "")

        if role not in {"user", "assistant"}:
            continue

        if not isinstance(content, str):
            continue

        content = content.strip()

        if role == "assistant":
            content = _clean_historical_citations(content)

        content = content[:MAX_HISTORY_CONTENT_CHARS]

        if not content:
            continue

        label = (
            "User"
            if role == "user"
            else "Previous assistant answer"
        )

        history_lines.append(
            f"{label}: {content}"
        )

    if not history_lines:
        return query

    history_context = "\n".join(history_lines)

    return f"""
PREVIOUS CONVERSATION CONTEXT:

The following conversation is provided only to understand
references and follow-up questions.

It is not independent factual evidence.
Do not treat historical assistant answers as verified evidence.
Use freshly retrieved document passages to support answers.

{history_context}

CURRENT USER QUESTION:

{query}
""".strip()


# ============================================================
# NODE 1: PREPARE CONVERSATION CONTEXT
# ============================================================

def prepare_contextual_query_node(
    state: ConversationState,
) -> dict[str, Any]:
    """Prepare the current question using saved conversation history."""

    contextualized_query = build_contextualized_query(
        query=state["query"],
        conversation_history=state.get(
            "conversation_history",
            [],
        ),
    )

    return {
        "contextualized_query": contextualized_query,
    }


# ============================================================
# NODE 2: VERIFIED ANSWER AND CONVERSATION MEMORY
# ============================================================

def answer_and_remember_node(
    state: ConversationState,
) -> dict[str, Any]:
    """
    Execute the verified LangGraph RAG pipeline and persist the turn.

    Every conversation turn now uses:
        - Hybrid retrieval.
        - Cross-Encoder reranking.
        - Grounded Gemini generation.
        - Citation validation.
        - Claim-level evidence verification.
        - Bounded correction retry.
        - Safe abstention.

    Previous conversation is used only to interpret follow-up
    questions. It is not treated as document evidence.
    """

    current_query = state["query"]

    contextualized_query = state.get(
        "contextualized_query",
        current_query,
    )

    response = run_graph_pipeline(
        query=contextualized_query,
        top_k=state.get("top_k", DEFAULT_TOP_K),
        candidate_k=state.get(
            "candidate_k",
            DEFAULT_CANDIDATE_K,
        ),
        rank_constant=state.get(
            "rank_constant",
            DEFAULT_RANK_CONSTANT,
        ),
        batch_size=state.get(
            "batch_size",
            DEFAULT_BATCH_SIZE,
        ),
        max_context_chars=state.get(
            "max_context_chars",
            DEFAULT_MAX_CONTEXT_CHARS,
        ),
        min_rerank_score=state.get(
            "min_rerank_score",
            MIN_RERANK_SCORE,
        ),
        owner_id=state.get("owner_id", "local-development"),
    )

    # Preserve the original user question in the public response.
    response = dict(response)
    response["query"] = current_query

    # Read existing checkpointed conversation history.
    history = list(
        state.get("conversation_history", [])
    )

    # Store the current turn.
    history.extend(
        [
            {
                "role": "user",
                "content": current_query,
            },
            {
                "role": "assistant",
                "content": response["answer"],
            },
        ]
    )

    # Keep only the most recent four exchanges.
    history = history[-MAX_HISTORY_MESSAGES:]

    return {
        "conversation_history": history,
        "final_response": response,
    }


# ============================================================
# BUILD CONVERSATION GRAPH
# ============================================================

def build_conversation_graph(
    checkpointer: Any = None,
):
    """
    Build the persistent conversation graph.

    A checkpointer preserves state between separate graph
    invocations using the same thread ID.

    When no checkpointer is supplied, the graph can still
    be used for isolated execution and testing.
    """

    builder = StateGraph(ConversationState)

    builder.add_node(
        "prepare_context",
        prepare_contextual_query_node,
    )

    builder.add_node(
        "answer_and_remember",
        answer_and_remember_node,
    )

    builder.add_edge(
        START,
        "prepare_context",
    )

    builder.add_edge(
        "prepare_context",
        "answer_and_remember",
    )

    builder.add_edge(
        "answer_and_remember",
        END,
    )

    return builder.compile(
        checkpointer=checkpointer,
    )


# ============================================================
# SHARED PERSISTENT GRAPH
# ============================================================

@lru_cache(maxsize=1)
def get_conversation_graph():
    """
    Return a reusable compiled conversation graph.

    The SQLite checkpointer is shared across conversations,
    while thread IDs keep their state isolated.
    """

    return build_conversation_graph(
        checkpointer=get_checkpointer(),
    )


def clear_conversation_graph_cache() -> None:
    """Clear the compiled graph cache during application shutdown."""

    get_conversation_graph.cache_clear()


# ============================================================
# PUBLIC CONVERSATION API
# ============================================================

def run_graph_chat(
    query: str,
    conversation_id: str,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rank_constant: int = DEFAULT_RANK_CONSTANT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    min_rerank_score: float = MIN_RERANK_SCORE,
    owner_id: str = "local-development",
) -> dict[str, Any]:
    """
    Run one message in a persistent, evidence-verified conversation.

    Conversation IDs are used as LangGraph thread IDs.

    Reusing a conversation ID restores its previously
    checkpointed conversation history.
    """

    query = query.strip()
    conversation_id = conversation_id.strip()

    if len(query) < 3:
        raise ValueError(
            "Question must contain at least 3 characters."
        )

    if not conversation_id:
        raise ValueError(
            "conversation_id cannot be empty."
        )

    if len(conversation_id) > 128:
        raise ValueError(
            "conversation_id is too long."
        )

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    if candidate_k < top_k:
        raise ValueError(
            "candidate_k must be greater than or equal to top_k."
        )

    if rank_constant < 1:
        raise ValueError(
            "rank_constant must be at least 1."
        )

    if batch_size < 1:
        raise ValueError(
            "batch_size must be at least 1."
        )

    if max_context_chars < 500:
        raise ValueError(
            "max_context_chars must be at least 500."
        )

    try:
        min_rerank_score = float(min_rerank_score)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "min_rerank_score must be a finite number."
        ) from exc

    if not (
        float("-inf") < min_rerank_score < float("inf")
    ):
        raise ValueError(
            "min_rerank_score must be finite."
        )

    if not owner_id:
        raise ValueError("An authenticated conversation owner is required.")

    initial_state: ConversationState = {
        "query": query,
        "owner_id": owner_id,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "rank_constant": rank_constant,
        "batch_size": batch_size,
        "max_context_chars": max_context_chars,
        "min_rerank_score": min_rerank_score,
    }

    # Do not supply conversation_history here.
    # The checkpointer restores it automatically using thread_id.
    config = {
        "configurable": {
            "thread_id": f"{owner_id}:{conversation_id}",
        },
        "recursion_limit": CHAT_RECURSION_LIMIT,
    }

    result = get_conversation_graph().invoke(
        initial_state,
        config=config,
    )

    response = result.get("final_response")

    if not isinstance(response, dict):
        raise RuntimeError(
            "Conversation graph did not produce a valid response."
        )

    return {
        **response,
        "conversation_id": conversation_id,
    }