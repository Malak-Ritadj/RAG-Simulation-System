
from pathlib import Path
import json

import faiss
import numpy as np


VECTOR_STORE_DIR = Path("data/vector_store")
INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
METADATA_PATH = VECTOR_STORE_DIR / "metadata.json"


def create_faiss_index(embeddings, chunks):
    """
    Create a FAISS index using cosine similarity.

    Normalized vectors + IndexFlatIP = cosine similarity.
    """

    vectors = np.asarray(embeddings, dtype=np.float32)

    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D matrix.")

    if len(vectors) != len(chunks):
        raise ValueError(
            "The number of embeddings must match the number of chunks."
        )

    # Normalize vectors so inner product equals cosine similarity.
    vectors = vectors.copy()
    faiss.normalize_L2(vectors)

    dimension = vectors.shape[1]

    # Exact similarity search using inner product.
    index = faiss.IndexFlatIP(dimension)

    # Add all document vectors.
    index.add(vectors)

    # FAISS stores vectors, not their original text.
    # Keep metadata in the same order as the vectors.
    metadata = []

    for chunk in chunks:
        metadata.append({
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "document_name": chunk["document_name"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "character_count": chunk["character_count"]
        })

    return index, metadata


def save_vector_store(index, metadata):
    """Save the FAISS index and its corresponding metadata."""

    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_PATH))

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)


def load_vector_store():
    """Load a previously saved FAISS index and metadata."""

    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Vector database not found. Build the index first."
        )

    index = faiss.read_index(str(INDEX_PATH))

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and metadata are inconsistent."
        )

    return index, metadata


def search_vector_store(query_embedding, index, metadata, top_k=5):
    """
    Search for the most similar chunks.

    query_embedding: one query vector
    index: FAISS index
    metadata: list of chunk information
    top_k: maximum number of results
    """

    if index is None or index.ntotal == 0:
        raise ValueError("The vector database is empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    query = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    if query.shape[1] != index.d:
        raise ValueError(
            f"Query dimension must be {index.d}, "
            f"but received {query.shape[1]}."
        )

    # Normalize the query using the same method as document vectors.
    faiss.normalize_L2(query)

    k = min(top_k, index.ntotal)

    scores, indices = index.search(query, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "similarity": float(score),
            **metadata[int(idx)]
        })

    return results
