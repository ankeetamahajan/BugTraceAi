
from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from rag.ingestion import load_all_documents


def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for document in documents:

        if document.metadata["record_type"] == "incident":

            parts = [document.page_content]

        else:

            parts = splitter.split_text(
                document.page_content
            )

        for index, content in enumerate(parts):

            metadata = document.metadata.copy()

            chunk_id = (
                f"{metadata['document_id']}"
                f"-CHUNK-{index + 1:03d}"
            )

            metadata["chunk_id"] = chunk_id
            metadata["chunk_index"] = index

            chunks.append(
                Document(
                    page_content=content,
                    metadata=metadata
                )
            )

    return chunks


if __name__ == "__main__":

    documents = load_all_documents()
    chunks = chunk_documents(documents)

    print("=" * 50)
    print("BugTrace AI - Document Chunking")
    print("=" * 50)

    print(f"Original documents: {len(documents)}")
    print(f"Generated chunks: {len(chunks)}")

    for chunk in chunks:

        print(
            chunk.metadata["chunk_id"],
            "| Characters:",
            len(chunk.page_content)
        )

    print("\nDocument chunking successful.")
