
import json
import time

from config import TOP_K

from rag.retrieval import retrieve_evidence

from rag.generator import (
    generate_investigation
)


def investigate(
    query,
    language=None,
    framework=None,
    environment=None,
    category=None,
    top_k=TOP_K
):

    start_time = time.perf_counter()

    evidence = retrieve_evidence(
        query=query,
        language=language,
        framework=framework,
        environment=environment,
        category=category,
        top_k=top_k
    )

    retrieval_time = time.perf_counter()

    report = generate_investigation(
        query=query,
        evidence=evidence
    )

    end_time = time.perf_counter()

    report["retrieval_details"] = {
        "documents_retrieved": len(evidence),

        "retrieval_time_seconds": round(
            retrieval_time - start_time,
            3
        ),

        "generation_time_seconds": round(
            end_time - retrieval_time,
            3
        ),

        "total_time_seconds": round(
            end_time - start_time,
            3
        )
    }

    report["retrieved_evidence"] = [
        {
            "chunk_id": item["chunk_id"],
            "document_id": item["document_id"],
            "title": item["title"],
            "reranker_score": item["reranker_score"]
        }
        for item in evidence
    ]

    return report


def run_demo():

    print("=" * 60)
    print("BugTrace AI - Investigation Assistant")
    print("=" * 60)

    print("Type 'exit' to stop.")
    print("Do not enter API keys or private credentials.")

    while True:

        query = input(
            "\nEnter software error: "
        ).strip()

        if query.lower() in {"exit", "quit"}:

            print("Investigation session ended.")
            break

        if not query:

            print("Please enter an error.")
            continue

        language = input(
            "Language (optional): "
        ).strip()

        environment = input(
            "Environment (optional): "
        ).strip()

        try:

            print("\nInvestigating...\n")

            report = investigate(
                query=query,
                language=language or None,
                environment=environment or None
            )

            print(
                json.dumps(
                    report,
                    indent=2,
                    ensure_ascii=False
                )
            )

        except Exception as error:

            print(
                "Investigation failed:",
                type(error).__name__
            )

            print(
                "Check retrieval, LLM connectivity, "
                "model availability and configuration."
            )


if __name__ == "__main__":

    run_demo()
