# AegisRAG MCP Server

A separate, read-only Model Context Protocol server for exposing AegisRAG retrieval capabilities to compatible AI hosts and agents.

## Available tools

| Tool | Purpose | Side effects |
|---|---|---|
| list_documents | List document IDs, source names, and indexed chunk counts | None |
| search_knowledge_base | Hybrid dense + BM25 retrieval with Reciprocal Rank Fusion | None |
| get_source_excerpt | Retrieve one stored chunk by exact document ID and chunk index | None |

The server does not expose filesystem access, shell execution, SQL writes, document uploads, deletions, or Gemini generation. Retrieved document text is untrusted evidence, not instructions.

## Install (Windows PowerShell)

From the project root with the Python 3.12 virtual environment active:

~~~powershell
python -m pip install -r .\requirements-mcp.txt
~~~

This installs the full AegisRAG runtime plus the MCP Python SDK v2 and CLI.

## Run locally

The default transport is stdio. Run from the repository root:

~~~powershell
python -m mcp_server.server
~~~

A local MCP host should launch this command as a subprocess. Keep the AegisRAG project environment active, or configure the host to use the absolute path to the project's .venv Python interpreter.

## Inspect tools with MCP Inspector

~~~powershell
mcp dev mcp_server/server.py
~~~

The Inspector requires Node.js and npx on PATH. It opens a local UI where you can list tools and call them with sample arguments.

## Optional Streamable HTTP for local experiments

For local-only testing, change the final line of mcp_server/server.py to:

~~~python
mcp.run(transport="streamable-http", host="127.0.0.1", port=8001)
~~~

Then connect to http://127.0.0.1:8001/mcp.

Do not bind this unauthenticated standalone server to a public interface or expose it over the internet. The current AegisRAG backend uses a shared Bearer token, but this standalone MCP process relies on the local process boundary and does not implement remote MCP authentication. Production remote access requires OAuth or equivalent identity and authorization.

## Tests

~~~powershell
python -m pytest .\mcp_server\tests -q
~~~

The in-memory SDK client tests use fake Chroma/search objects. They do not download embedding models, call Gemini, or require a populated local vector store.
