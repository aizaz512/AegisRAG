# AegisRAG: each technology explained

## 1. Hugging Face Hub
A model and dataset registry. We obtain a model by its repository ID and inspect its model card, task, license, intended use, limitations, and files. The Hub itself is not the model and is not a vector database.

## 2. Transformers
A Python ecosystem for transformer architectures, tokenizers, model weights, and inference/training utilities. A tokenizer converts text into token IDs. The transformer model processes those IDs. In AegisRAG, token-aware chunk sizing and model inspection are planned; the actual retrieval embeddings are produced by Sentence Transformers.

## 3. Sentence Transformers
A library and model family for turning sentences/passages into fixed-size dense vectors. AegisRAG uses `sentence-transformers/all-MiniLM-L6-v2` as its CPU-friendly starting model. Same model/settings must be used for indexing and query embeddings.

## 4. RAG
Retrieval-Augmented Generation is an application architecture: retrieve relevant external knowledge first, then pass it to a generative model. RAG can improve grounding and freshness, but it does not guarantee truth. Poor retrieval, weak source material, or poor prompts can still yield wrong answers.

## 5. Chroma
A vector store/database. It persists embeddings plus document text/metadata and supports nearest-neighbor retrieval and metadata filters. It does not generate answers.

## 6. LangChain
Reusable integrations and abstractions for documents, splitters, embeddings, vector stores, prompts, chat models, and tools. It helps wire components together; it is not the underlying LLM.

## 7. LangGraph
A graph runtime for multi-step, stateful workflows. Nodes are functions; edges define the next step; conditional edges decide where the workflow goes. A graph can track retrieval attempts, evidence quality, tool calls, retries, and human approval. It is not a model.

## 8. MCP (Model Context Protocol)
A standardized protocol for AI applications to discover and call tools/resources/prompts hosted by an MCP server. Example AegisRAG tools: `search_knowledge_base`, `list_sources`, and `get_source_excerpt`. MCP is complementary to REST APIs and RAG: it standardizes tool access, while RAG retrieves relevant information for answering.

## 9. Gemini (generative LLM)
A hosted language model called through an API. It drafts an answer from retrieved excerpts. The embedding model and the answer-generation model are separate models with separate jobs.

## 10. FastAPI and React
FastAPI exposes the backend over HTTP and validates requests/responses. React presents upload, chat, sources, and trace views to users. React calls FastAPI; it does not directly access Chroma or the API key.

## 11. LangSmith and evaluation
LangSmith can capture traces and help inspect latency, model calls, tool calls, and failures. A separate evaluation dataset should test expected retrieval and answer behavior. Track retrieval Recall@k/MRR, citation coverage, unsupported-answer rate, latency, and token/cost usage. Metrics must be measured, not invented.

## 12. Guardrails
Ordinary application checks around input size, allowed file types, prompt-injection boundaries, tool permissions, source validation, rate limits, and abstention. No single guardrail makes an LLM fully safe.
