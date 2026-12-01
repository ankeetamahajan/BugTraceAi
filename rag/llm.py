
import json
from functools import lru_cache

from groq import Groq
from huggingface_hub import InferenceClient

from config import (
    LLM_PROVIDER,
    GROQ_API_KEY,
    GROQ_MODEL_ID,
    HF_TOKEN,
    HF_MODEL_ID
)


@lru_cache(maxsize=1)
def get_groq_client():

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing from .env"
        )

    return Groq(
        api_key=GROQ_API_KEY,
        timeout=60.0
    )


@lru_cache(maxsize=1)
def get_hf_client():

    if not HF_TOKEN or not HF_MODEL_ID:
        raise ValueError(
            "Hugging Face configuration is incomplete."
        )

    return InferenceClient(
        provider="auto",
        token=HF_TOKEN,
        timeout=60
    )


def generate_response(
    messages,
    max_tokens=2048,
    temperature=0.3
):

    provider = LLM_PROVIDER.strip().lower()

    if provider == "groq":

        client = get_groq_client()

        response = client.chat.completions.create(
            model=GROQ_MODEL_ID,
            messages=messages,
            max_completion_tokens=max_tokens,
            temperature=temperature
        )

    elif provider == "huggingface":

        client = get_hf_client()

        response = client.chat_completion(
            model=HF_MODEL_ID,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )

    else:

        raise ValueError(
            f"Unsupported LLM provider: {provider}"
        )

    content = response.choices[0].message.content

    if not content or not content.strip():

        raise RuntimeError(
            "The LLM returned an empty response."
        )

    return content.strip()


if __name__ == "__main__":

    print("=" * 50)
    print("BugTrace AI - LLM Connection Test")
    print("=" * 50)

    print("Provider:", LLM_PROVIDER)

    print(
        "Model:",
        GROQ_MODEL_ID
        if LLM_PROVIDER.strip().lower() == "groq"
        else HF_MODEL_ID
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful Python assistant. "
                "Return valid JSON only. "
                "Do not include Markdown."
            )
        },
        {
            "role": "user",
            "content": (
                "Explain ModuleNotFoundError in Python. "
                "Return a JSON object containing "
                "cause and solution."
            )
        }
    ]

    answer = generate_response(messages)

    print("\nResponse:")
    print(answer)

    print("\nLLM connection successful.")

    data = json.loads(answer)

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")

    for field in ("cause", "solution"):
        if not isinstance(data.get(field), str):
            raise ValueError(f"Invalid field: {field}")

    print("JSON output validation successful.")
