
from config import validate_config

from rag.ingestion import load_all_documents
from rag.chunking import chunk_documents

from rag.vector_store import (
    index_documents,
    get_document_count
)


def build_index():

    validate_config()

    print("=" * 50)
    print("BugTrace AI - Knowledge Base Indexing")
    print("=" * 50)

    print("\n[1/4] Loading documents...")

    documents = load_all_documents()

    print(f"Documents loaded: {len(documents)}")

    print("\n[2/4] Preparing document chunks...")

    chunks = chunk_documents(documents)

    print(f"Chunks created: {len(chunks)}")

    print("\n[3/4] Generating embeddings and indexing...")

    indexed_count = index_documents(chunks)

    print(f"Documents indexed: {indexed_count}")

    print("\n[4/4] Verifying vector database...")

    stored_count = get_document_count()

    print(f"Documents stored: {stored_count}")

    if stored_count != indexed_count:
        raise RuntimeError(
            "Indexed document count does not match database."
        )

    print("\n" + "=" * 50)
    print("Knowledge base indexing successful.")
    print("=" * 50)


if __name__ == "__main__":
    build_index()
