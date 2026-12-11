
import time

from src.embeddings.embedder import load_embedding_model
from src.retrieval.vector_store import search_vector_store


def retrieve_documents(
    query,
    index,
    metadata,
    top_k=5,
    model=None,
    similarity_threshold=None
):
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if index is None or index.ntotal == 0:
        raise ValueError("Vector database is empty.")

    if not metadata:
        raise ValueError("No document metadata available.")

    if len(metadata) != index.ntotal:
        raise ValueError("FAISS index and metadata are inconsistent.")

    if top_k <= 0:
        raise ValueError("Top-K must be positive.")

    if similarity_threshold is not None:
        if not -1 <= similarity_threshold <= 1:
            raise ValueError("Threshold must be between -1 and 1.")

    # STEP 1: LOAD EMBEDDING MODEL
    if model is None:
        model = load_embedding_model()

    # STEP 2: QUERY EMBEDDING
    embedding_start = time.perf_counter()

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        show_progress_bar=False
    )[0]

    embedding_time = time.perf_counter() - embedding_start

    # STEP 3: SIMILARITY SEARCH
    search_start = time.perf_counter()

    results = search_vector_store(
        query_embedding=query_embedding,
        index=index,
        metadata=metadata,
        top_k=top_k
    )

    search_time = time.perf_counter() - search_start

    # STEP 4: APPLY SIMILARITY THRESHOLD
    if similarity_threshold is not None:
        results = [
            result for result in results
            if result.get("similarity", 0) >= similarity_threshold
        ]

    # STEP 5: RANK FILTERED RESULTS
    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    return {
        "query": query,
        "query_embedding": query_embedding,
        "results": results,
        "embedding_time": embedding_time,
        "search_time": search_time,
        "retrieval_time": embedding_time + search_time,
        "similarity_threshold": similarity_threshold,
        "retrieved_count": len(results)
    }
