
from functools import lru_cache

from langchain_chroma import Chroma

from config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    TOP_K
)

from rag.embeddings import get_embedding_model


@lru_cache(maxsize=1)
def get_vector_store():

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=str(CHROMA_DIR)
    )


def index_documents(documents):

    if not documents:
        raise ValueError("No documents available for indexing.")

    store = get_vector_store()

    ids = [
        document.metadata["chunk_id"]
        for document in documents
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    existing = store.get(include=["metadatas"])
    existing_ids = set(existing["ids"])

    store.add_documents(
        documents=documents,
        ids=ids
    )

    stale_ids = existing_ids - set(ids)

    if stale_ids:
        store.delete(ids=list(stale_ids))

    return len(ids)


def semantic_search(query, k=TOP_K, filters=None):

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    store = get_vector_store()

    if not store.get(limit=1, include=["metadatas"])["ids"]:
        raise RuntimeError(
            "Knowledge base is empty. "
            "Run python -m rag.build_index first."
        )

    return store.similarity_search_with_score(
        query=query,
        k=k,
        filter=filters
    )


def get_document_count():

    store = get_vector_store()

    return len(store.get(include=["metadatas"])["ids"])
