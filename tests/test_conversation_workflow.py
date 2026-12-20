from __future__ import annotations

import app.graph.conversation as conversation

from langgraph.checkpoint.memory import MemorySaver


def make_mock_response(query: str) -> dict:
    return {
        "query": query,
        "answer": (
            "A context window stores the current working context [S1]."
        ),
        "sources": [
            {
                "source_id": "S1",
                "source": "guide.pdf",
                "page": 1,
            }
        ],
        "candidate_count": 5,
        "retrieved_count": 1,
        "retrieval_method": "hybrid_rrf_plus_cross_encoder",
        "reranker_model": "test-reranker",
        "generation_used": True,
    }


def test_first_message_has_no_previous_history(monkeypatch):

    captured_queries = []

    def fake_graph_pipeline(**kwargs):
        captured_queries.append(kwargs["query"])
        return make_mock_response(kwargs["query"])

    monkeypatch.setattr(
        conversation,
        "run_graph_pipeline",
        fake_graph_pipeline,
    )

    graph = conversation.build_conversation_graph(
        checkpointer=MemorySaver()
    )

    result = graph.invoke(
        {
            "query": "What is a context window?"
        },
        config={
            "configurable": {
                "thread_id": "conversation-1"
            }
        },
    )

    assert captured_queries[0] == (
        "What is a context window?"
    )

    assert result["final_response"]["query"] == (
        "What is a context window?"
    )

    assert result["final_response"]["retrieved_count"] == 1

    assert len(result["conversation_history"]) == 2


def test_follow_up_uses_previous_conversation(monkeypatch):

    captured_queries = []

    def fake_graph_pipeline(**kwargs):
        captured_queries.append(kwargs["query"])
        return make_mock_response(kwargs["query"])

    monkeypatch.setattr(
        conversation,
        "run_graph_pipeline",
        fake_graph_pipeline,
    )

    graph = conversation.build_conversation_graph(
        checkpointer=MemorySaver()
    )

    config = {
        "configurable": {
            "thread_id": "conversation-followup"
        }
    }

    graph.invoke(
        {
            "query": "What is a context window?"
        },
        config=config,
    )

    result = graph.invoke(
        {
            "query": "Explain that in more detail."
        },
        config=config,
    )

    second_query = captured_queries[1]

    assert "What is a context window?" in second_query

    assert "context window stores the current working context" in (
        second_query
    )

    assert "Explain that in more detail." in second_query

    # Historical citations must not become current source citations.
    assert "[S1]" not in second_query

    assert result["final_response"]["query"] == (
        "Explain that in more detail."
    )


def test_conversation_threads_are_isolated(monkeypatch):

    captured_queries = []

    def fake_graph_pipeline(**kwargs):
        captured_queries.append(kwargs["query"])
        return make_mock_response(kwargs["query"])

    monkeypatch.setattr(
        conversation,
        "run_graph_pipeline",
        fake_graph_pipeline,
    )

    graph = conversation.build_conversation_graph(
        checkpointer=MemorySaver()
    )

    graph.invoke(
        {
            "query": "What is a context window?"
        },
        config={
            "configurable": {
                "thread_id": "thread-A"
            }
        },
    )

    graph.invoke(
        {
            "query": "What is persistent memory?"
        },
        config={
            "configurable": {
                "thread_id": "thread-B"
            }
        },
    )

    assert len(captured_queries) == 2

    assert captured_queries[0] == (
        "What is a context window?"
    )

    assert captured_queries[1] == (
        "What is persistent memory?"
    )


def test_old_citations_are_removed_from_history():

    cleaned = conversation._clean_historical_citations(
        "Previous answer [S1, S2] and another point [S3]."
    )

    assert cleaned == (
        "Previous answer  and another point ."
    )


def test_conversation_history_is_bounded(monkeypatch):

    def fake_graph_pipeline(**kwargs):
        return make_mock_response(kwargs["query"])

    monkeypatch.setattr(
        conversation,
        "run_graph_pipeline",
        fake_graph_pipeline,
    )

    graph = conversation.build_conversation_graph(
        checkpointer=MemorySaver()
    )

    config = {
        "configurable": {
            "thread_id": "bounded-conversation"
        }
    }

    for index in range(7):
        graph.invoke(
            {
                "query": f"Question number {index}?"
            },
            config=config,
        )

    state = graph.get_state(config)

    history = state.values["conversation_history"]

    assert len(history) == conversation.MAX_HISTORY_MESSAGES

    assert history[-2]["content"] == "Question number 6?"


def test_verified_pipeline_receives_all_retrieval_parameters(
    monkeypatch,
):

    captured = {}

    def fake_graph_pipeline(**kwargs):
        captured.update(kwargs)

        return make_mock_response(kwargs["query"])

    monkeypatch.setattr(
        conversation,
        "run_graph_pipeline",
        fake_graph_pipeline,
    )

    result = conversation.answer_and_remember_node(
        {
            "query": "Explain context windows.",
            "contextualized_query": (
                "Previous conversation context\n"
                "CURRENT USER QUESTION:\n"
                "Explain context windows."
            ),
            "conversation_history": [],
            "top_k": 4,
            "candidate_k": 18,
            "rank_constant": 55,
            "batch_size": 3,
            "max_context_chars": 9000,
            "min_rerank_score": -4.5,
        }
    )

    assert captured["query"] == (
        "Previous conversation context\n"
        "CURRENT USER QUESTION:\n"
        "Explain context windows."
    )

    assert captured["top_k"] == 4
    assert captured["candidate_k"] == 18
    assert captured["rank_constant"] == 55
    assert captured["batch_size"] == 3
    assert captured["max_context_chars"] == 9000
    assert captured["min_rerank_score"] == -4.5

    # The external response must contain the actual user question.
    assert result["final_response"]["query"] == (
        "Explain context windows."
    )


def test_public_chat_restores_thread_and_returns_conversation_id(
    monkeypatch,
):

    class FakeGraph:

        def __init__(self):
            self.initial_state = None
            self.config = None

        def invoke(self, initial_state, config):
            self.initial_state = initial_state
            self.config = config

            return {
                "final_response": make_mock_response(
                    initial_state["query"]
                )
            }

    fake_graph = FakeGraph()

    monkeypatch.setattr(
        conversation,
        "get_conversation_graph",
        lambda: fake_graph,
    )

    result = conversation.run_graph_chat(
        query="What is a context window?",
        conversation_id="persistent-thread-123",
        top_k=4,
        candidate_k=16,
        rank_constant=50,
        batch_size=2,
        max_context_chars=8000,
        min_rerank_score=-4.0,
    )

    assert fake_graph.initial_state["query"] == (
        "What is a context window?"
    )

    assert "conversation_history" not in fake_graph.initial_state

    assert fake_graph.config["configurable"]["thread_id"] == (
        "local-development:persistent-thread-123"
    )

    assert result["conversation_id"] == (
        "persistent-thread-123"
    )

    assert result["retrieved_count"] == 1