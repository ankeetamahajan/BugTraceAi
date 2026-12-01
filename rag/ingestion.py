
import json

from langchain_core.documents import Document

from config import DATA_DIR


def load_incidents():

    file_path = DATA_DIR / "incidents.json"

    with file_path.open("r", encoding="utf-8") as file:
        incidents = json.load(file)

    documents = []

    for incident in incidents:

        content = "\n".join([
            f"Title: {incident['title']}",
            f"Error: {incident['error_message']}",
            f"Description: {incident['description']}",
            f"Possible root cause: {incident['root_cause']}",
            f"Solution: {incident['solution']}",
            f"Verification: {incident['verification']}",
            f"Keywords: {', '.join(incident['keywords'])}",
        ])

        metadata = {
            "document_id": incident["incident_id"],
            "title": incident["title"],
            "language": incident["language"],
            "framework": incident["framework"],
            "environment": incident["environment"],
            "category": incident["category"],
            "error_type": incident["error_type"],
            "severity": incident["severity"],
            "source_type": incident["source_type"],
            "source_url": incident["source_url"],
            "record_type": "incident",
        }

        documents.append(
            Document(
                page_content=content,
                metadata=metadata
            )
        )

    return documents


def load_documentation():

    file_path = DATA_DIR / "documentation.json"

    with file_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    documents = []

    for record in records:

        content = "\n".join([
            f"Title: {record['title']}",
            f"Content: {record['content']}",
            f"Keywords: {', '.join(record['keywords'])}",
        ])

        metadata = {
            "document_id": record["document_id"],
            "title": record["title"],
            "language": record["language"],
            "framework": record["framework"],
            "environment": record["environment"],
            "category": record["category"],
            "source_type": record["source_type"],
            "source_url": record["source_url"],
            "record_type": "documentation",
        }

        documents.append(
            Document(
                page_content=content,
                metadata=metadata
            )
        )

    return documents


def load_all_documents():

    incidents = load_incidents()
    documentation = load_documentation()

    return incidents + documentation


if __name__ == "__main__":

    documents = load_all_documents()

    print("=" * 50)
    print("BugTrace AI - Data Ingestion")
    print("=" * 50)

    print(f"Incident documents: {len(load_incidents())}")
    print(f"Technical documents: {len(load_documentation())}")
    print(f"Total documents: {len(documents)}")

    print("\nSample document:")
    print(documents[0].page_content)

    print("\nSample metadata:")
    print(documents[0].metadata)

    print("\nData ingestion successful.")
