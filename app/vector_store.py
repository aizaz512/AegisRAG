from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma

from app.config import settings
from app.embeddings import get_embedding_model


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Create or reopen the persistent local Chroma collection."""
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embedding_model(),
        persist_directory=str(settings.chroma_directory),
        collection_metadata={"hnsw:space": "cosine"},
    )


def get_collection_count() -> int:
    """Return the current number of indexed chunks in the shared Chroma collection."""
    store = get_vector_store()
    collection = getattr(store, "_collection", None)
    if collection is None or not callable(getattr(collection, "count", None)):
        raise RuntimeError("The Chroma collection count is unavailable.")
    return int(collection.count())
