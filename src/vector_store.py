import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables from .env if present (never hardcode API keys)
load_dotenv()

DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.json")
DEFAULT_VECTOR_STORE_DIR = Path("data/vector_store/faiss_index")
DEFAULT_HF_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "models/gemini-embedding-001"


def load_chunks(chunks_path: str | Path = DEFAULT_CHUNKS_PATH) -> list[dict[str, Any]]:
    """Load pre-processed text chunks and metadata from a JSON file."""
    path = Path(chunks_path)
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found at: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not data:
        raise ValueError("chunks.json must contain a non-empty list of chunk objects.")

    validated_chunks: list[dict[str, Any]] = []
    for idx, item in enumerate(data):
        text = item.get("text", "").strip()
        metadata = item.get("metadata", {})
        if not text:
            continue
        validated_chunks.append(
            {
                "text": text,
                "metadata": {
                    "source": metadata.get("source", "unknown"),
                    "page": metadata.get("page", "N/A"),
                    "chunk_index": idx,
                },
            }
        )

    if not validated_chunks:
        raise ValueError("No valid non-empty text chunks found in chunks.json.")

    return validated_chunks


def get_embedding_model(
    provider: str = "huggingface",
    model_name: str | None = None,
):
    """Initialize embedding model ('huggingface' by default, or 'gemini' via env var)."""
    provider_normalized = provider.strip().lower()

    if provider_normalized == "huggingface":
        selected_model = model_name or DEFAULT_HF_MODEL
        return HuggingFaceEmbeddings(model_name=selected_model)

    if provider_normalized == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment variables."
            )
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError as exc:
            raise ImportError(
                "Install 'langchain-google-genai' to use Gemini embeddings."
            ) from exc

        selected_model = model_name or DEFAULT_GEMINI_MODEL
        return GoogleGenerativeAIEmbeddings(
            model=selected_model,
            google_api_key=api_key,
        )

    raise ValueError(
        f"Unsupported embedding provider '{provider}'. Use 'huggingface' or 'gemini'."
    )


def chunks_to_documents(chunks: list[dict[str, Any]]) -> list[Document]:
    """Convert chunk dictionaries into LangChain Document objects."""
    return [
        Document(page_content=chunk["text"], metadata=chunk.get("metadata", {}))
        for chunk in chunks
    ]


def build_and_save_vector_store(
    chunks: list[dict[str, Any]] | None = None,
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
    persist_dir: str | Path = DEFAULT_VECTOR_STORE_DIR,
    provider: str = "huggingface",
    model_name: str | None = None,
    batch_size: int = 50,
    pause_seconds: float = 0.5,
) -> FAISS:
    """Build a FAISS vector store from chunks and persist it locally."""
    if chunks is None:
        chunks = load_chunks(chunks_path)

    documents = chunks_to_documents(chunks)
    embeddings = get_embedding_model(provider=provider, model_name=model_name)

    if provider.strip().lower() == "huggingface":
        vector_store = FAISS.from_documents(documents=documents, embedding=embeddings)
    else:
        vector_store = None
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            if vector_store is None:
                vector_store = FAISS.from_documents(documents=batch, embedding=embeddings)
            else:
                vector_store.add_documents(batch)
            if i + batch_size < len(documents):
                time.sleep(pause_seconds)

    if vector_store is None:
        raise ValueError("Failed to create vector store: no documents were indexed.")

    save_path = Path(persist_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(save_path))

    return vector_store


def load_vector_store(
    persist_dir: str | Path = DEFAULT_VECTOR_STORE_DIR,
    provider: str = "huggingface",
    model_name: str | None = None,
) -> FAISS:
    """Load a previously saved FAISS vector store from disk using the same embedding model."""
    save_path = Path(persist_dir)
    if not save_path.exists():
        raise FileNotFoundError(
            f"Vector store directory not found at: {save_path}. Build it first."
        )

    embeddings = get_embedding_model(provider=provider, model_name=model_name)
    return FAISS.load_local(
        str(save_path),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )


if __name__ == "__main__":
    loaded_chunks = load_chunks()
    store = build_and_save_vector_store(chunks=loaded_chunks, provider="huggingface")
    print(f"Indexed {len(loaded_chunks)} chunks into '{DEFAULT_VECTOR_STORE_DIR}'.")

    test_query = "What are early signs of Alzheimer's disease?"
    results = store.similarity_search(test_query, k=2)
    for i, doc in enumerate(results, start=1):
        print(
            f"\n[Result {i}] Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')}"
        )
        print(doc.page_content[:200].replace("\n", " ") + "...")