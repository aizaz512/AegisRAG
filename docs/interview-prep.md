# AegisRAG — Interview Preparation

Use these concise explanations, then explain the actual implementation and trade-offs.

## What problem does AegisRAG solve?
It helps users query internal documents and receive answers grounded in retrieved source passages, with source citations and an abstention path when evidence is insufficient.

## Explain the end-to-end RAG pipeline.
Documents are parsed, split into overlapping chunks, embedded, and stored with metadata. At query time, the question is embedded, relevant chunks are retrieved, and a generative LLM uses those chunks as context to draft an answer. The application validates the cited sources before returning the answer.

## What is the difference between an embedding model and an LLM?
An embedding model maps text to vectors for similarity search. A generative LLM produces language. A RAG system commonly uses both, often as two distinct models.

## What does LangChain do?
It supplies reusable interfaces and integrations for documents, text splitters, embedding models, vector stores, chat models, prompts, and tools.

## Why use LangGraph?
RAG applications can require branching: retry retrieval if evidence is weak, ask for clarification, call a tool, or abstain. LangGraph represents that process as nodes connected by conditional edges and shared state.

## What does MCP add?
MCP standardizes how an AI application discovers and invokes tools/resources exposed by another process or service. It complements RAG and REST APIs; it does not replace them.

## Why Chroma?
It provides local persistent vector storage with text and metadata, making it suitable for a laptop-friendly prototype. For a larger deployment, evaluate operational, scaling, backup, and tenant-isolation requirements before choosing a vector database.

## What should you measure?
- Retrieval Recall@k and MRR against labeled questions and relevant source chunks.
- Citation coverage: how often claims have valid source references.
- Unsupported-answer rate and correct abstention rate.
- End-to-end latency, model latency, token usage, and cost.

Do not invent a score. Build a fixed evaluation set and report the date, model, configuration, and test method.
