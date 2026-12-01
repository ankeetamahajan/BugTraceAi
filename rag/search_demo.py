
from rag.vector_store import semantic_search


def run_search_demo():

    print("=" * 60)
    print("BugTrace AI - Semantic Search")
    print("=" * 60)

    print("Enter a software error to search.")
    print("Type 'exit' to stop.")

    while True:

        query = input("\nEnter error: ").strip()

        if query.lower() in {"exit", "quit"}:
            print("Search session ended.")
            break

        if not query:
            print("Please enter an error message.")
            continue

        try:

            results = semantic_search(query, k=3)

            print("\n" + "=" * 60)
            print("Retrieved Evidence")
            print("=" * 60)

            if not results:
                print("No matching documents found.")
                continue

            for rank, (document, distance) in enumerate(
                results,
                start=1
            ):

                metadata = document.metadata

                print(f"\nResult {rank}")
                print("-" * 50)

                print("ID:", metadata["document_id"])
                print("Title:", metadata["title"])
                print("Framework:", metadata["framework"])
                print("Environment:", metadata["environment"])
                print("Distance:", round(distance, 4))

                print("\nContent:")
                print(document.page_content)

                print("\nSource type:")
                print(metadata["source_type"])

                print("Reference URL:")
                print(metadata["source_url"])

        except Exception as error:

            print(f"Search failed: {error}")


if __name__ == "__main__":
    run_search_demo()
