
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )


if __name__ == "__main__":

    print("=" * 50)
    print("BugTrace AI - Embedding Model")
    print("=" * 50)

    print(f"Loading model: {EMBEDDING_MODEL}")

    model = get_embedding_model()

    sample_text = (
        "FastAPI package is missing inside Docker."
    )

    vector = model.embed_query(sample_text)

    print("\nOriginal text:")
    print(sample_text)

    print("\nEmbedding dimensions:", len(vector))

    print("\nFirst 10 embedding values:")
    print(vector[:10])

    assert len(vector) == 384, (
        "Unexpected embedding dimensions."
    )

    print("\nEmbedding model working successfully.")
