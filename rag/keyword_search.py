
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from rag.ingestion import load_all_documents
from rag.chunking import chunk_documents
from rag.metadata_filter import matches_filter


def tokenize(text):

    return re.findall(
        r"[a-zA-Z0-9_]+",
        text.lower()
    )


@lru_cache(maxsize=1)
def get_keyword_index():

    documents = chunk_documents(
        load_all_documents()
    )

    tokenized_documents = [
        tokenize(document.page_content)
        for document in documents
    ]

    if not tokenized_documents:
        raise ValueError(
            "No documents available for BM25."
        )

    bm25 = BM25Okapi(tokenized_documents)

    return bm25, documents


def keyword_search(query, k=5, filters=None):

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if k <= 0:
        raise ValueError("k must be positive.")

    bm25, documents = get_keyword_index()

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indices:

        document = documents[index]

        if not matches_filter(
            document.metadata,
            filters
        ):
            continue

        if scores[index] <= 0:
            continue

        results.append((
            document,
            float(scores[index])
        ))

        if len(results) >= k:
            break

    return results


if __name__ == "__main__":

    query = (
        "ModuleNotFoundError: "
        "No module named 'fastapi' inside Docker"
    )

    print("BugTrace AI - BM25 Search")
    print("Query:", query)

    results = keyword_search(query, k=3)

    for rank, (document, score) in enumerate(
        results, start=1
    ):

        print(
            f"{rank}. "
            f"{document.metadata['document_id']} | "
            f"BM25 score: {score:.4f}"
        )

        print(document.metadata["title"])
