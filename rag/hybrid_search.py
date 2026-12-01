
from config import CANDIDATE_K

from rag.vector_store import semantic_search
from rag.keyword_search import keyword_search


def reciprocal_rank_fusion(
    ranked_lists,
    rank_constant=60
):

    fused_scores = {}
    documents = {}

    for ranked_list in ranked_lists:

        for rank, (document, _) in enumerate(
            ranked_list, start=1
        ):

            chunk_id = document.metadata["chunk_id"]

            documents[chunk_id] = document

            score = 1 / (rank_constant + rank)

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + score
            )

    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    return [
        (documents[chunk_id], fused_scores[chunk_id])
        for chunk_id in ranked_ids
    ]


def hybrid_search(
    query,
    k=CANDIDATE_K,
    filters=None
):

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if k <= 0:
        raise ValueError("k must be positive.")

    vector_results = semantic_search(
        query=query,
        k=k,
        filters=filters
    )

    keyword_results = keyword_search(
        query=query,
        k=k,
        filters=filters
    )

    combined_results = reciprocal_rank_fusion([
        vector_results,
        keyword_results
    ])

    return combined_results[:k]


if __name__ == "__main__":

    query = (
        "ModuleNotFoundError: "
        "No module named 'fastapi' inside Docker"
    )

    print("BugTrace AI - Hybrid Search")

    results = hybrid_search(query, k=5)

    for rank, (document, score) in enumerate(
        results, start=1
    ):

        print(
            f"{rank}. "
            f"{document.metadata['document_id']} | "
            f"RRF score: {score:.6f}"
        )

        print(document.metadata["title"])
