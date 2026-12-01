
from functools import lru_cache

from sentence_transformers import CrossEncoder

from config import RERANKER_MODEL, TOP_K


@lru_cache(maxsize=1)
def get_reranker():

    return CrossEncoder(
        RERANKER_MODEL,
        device="cpu"
    )


def rerank_documents(
    query,
    candidates,
    top_k=TOP_K
):

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if not candidates:
        return []

    model = get_reranker()

    documents = [
        document
        for document, _ in candidates
    ]

    pairs = [
        (query, document.page_content)
        for document in documents
    ]

    scores = model.predict(
        pairs,
        show_progress_bar=False
    )

    results = [
        (document, float(score))
        for document, score in zip(
            documents,
            scores
        )
    ]

    results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return results[:top_k]


if __name__ == "__main__":

    from rag.hybrid_search import hybrid_search

    query = (
        "ModuleNotFoundError: "
        "No module named 'fastapi' inside Docker"
    )

    candidates = hybrid_search(query)

    results = rerank_documents(
        query,
        candidates,
        top_k=3
    )

    print("BugTrace AI - Cross-Encoder Reranking")

    for rank, (document, score) in enumerate(
        results, start=1
    ):

        print(
            f"{rank}. "
            f"{document.metadata['document_id']} | "
            f"Reranker score: {score:.4f}"
        )

        print(document.metadata["title"])
