
from config import TOP_K, CANDIDATE_K

from rag.metadata_filter import (
    build_metadata_filter
)

from rag.hybrid_search import hybrid_search
from rag.reranker import rerank_documents


def retrieve_evidence(
    query,
    language=None,
    framework=None,
    environment=None,
    category=None,
    top_k=TOP_K
):

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not 1 <= top_k <= CANDIDATE_K:
        raise ValueError(
            "Invalid number of final results."
        )

    filters = build_metadata_filter(
        language=language,
        framework=framework,
        environment=environment,
        category=category
    )

    candidates = hybrid_search(
        query=query,
        k=CANDIDATE_K,
        filters=filters
    )

    results = rerank_documents(
        query=query,
        candidates=candidates,
        top_k=top_k
    )

    evidence = []

    for rank, (document, score) in enumerate(
        results, start=1
    ):

        metadata = document.metadata

        evidence.append({
            "rank": rank,
            "document_id": metadata["document_id"],
            "chunk_id": metadata["chunk_id"],
            "title": metadata["title"],
            "content": document.page_content,
            "language": metadata["language"],
            "framework": metadata["framework"],
            "environment": metadata["environment"],
            "record_type": metadata["record_type"],
            "source_type": metadata["source_type"],
            "source_url": metadata["source_url"],
            "reranker_score": score
        })

    return evidence


if __name__ == "__main__":

    query = (
        "ModuleNotFoundError: "
        "No module named 'fastapi' inside Docker"
    )

    print("=" * 60)
    print("BugTrace AI - Advanced Retrieval")
    print("=" * 60)

    evidence = retrieve_evidence(
        query=query,
        language="Python",
        environment="Docker",
        top_k=3
    )

    if not evidence:
        print("No matching evidence found.")

    for item in evidence:

        print(f"\nRank: {item['rank']}")
        print("ID:", item["document_id"])
        print("Title:", item["title"])
        print("Environment:", item["environment"])
        print(
            "Reranker score:",
            round(item["reranker_score"], 4)
        )

        print("\nContent:")
        print(item["content"])

        print("\nSource:")
        print(item["source_url"])

        print("-" * 60)

    print("\nAdvanced retrieval completed.")
