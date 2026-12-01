
import json

from agents.graph import run_agent


def run_demo():

    print("=" * 60)
    print("BugTrace AI - Agentic RAG Assistant")
    print("=" * 60)

    print("Type 'exit' to stop.")
    print(
        "Do not enter API keys "
        "or private credentials."
    )

    while True:

        query = input(
            "\nEnter software error: "
        ).strip()

        if query.lower() in {"exit", "quit"}:

            print("Session ended.")
            break

        language = input(
            "Language (optional): "
        ).strip()

        environment = input(
            "Environment (optional): "
        ).strip()

        try:

            print("\nAgent investigating...\n")

            report = run_agent(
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
                "Agent execution failed:",
                type(error).__name__
            )

            print(
                "Check retrieval, configuration "
                "and LLM connectivity."
            )


if __name__ == "__main__":
    run_demo()
