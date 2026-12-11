import hashlib
import json
import time
import uuid
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.document_processing.extractor import extract_document
from src.document_processing.chunker import chunk_text

from src.embeddings.embedder import (
    load_embedding_model,
    generate_embeddings,
    MODEL_NAME
)

from src.retrieval.vector_store import (
    create_faiss_index,
    save_vector_store,
    load_vector_store,
    INDEX_PATH,
    METADATA_PATH
)

from src.retrieval.retriever import retrieve_documents
from src.generation.llm import generate_answer


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="RAG Simulation System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

UPLOAD_DIR = Path("data/uploads")
VECTOR_DIR = Path("data/vector_store")
EXPERIMENTS_PATH = Path("data/experiment_history.csv")
EVALUATION_QUESTIONS_PATH = Path("evaluation_questions.json")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SESSION STATE
# ============================================================

def initialize_session_state():

    defaults = {
        "documents": {},
        "chunks": [],
        "index": None,
        "metadata": [],
        "embedding_model": None,
        "query_history": [],
        "chat_history": [],
        "chunk_size": 500,
        "chunk_overlap": 100,
        "last_simulation": None,
        "documents_loaded": False,
        "experiment_history_loaded": False,
        "retrieval_evaluation_results": None
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Load previously uploaded documents when the app starts.
    if not st.session_state.documents_loaded:
        load_saved_documents()
        st.session_state.documents_loaded = True

    # Restore experiment history once per Streamlit session.
    if not st.session_state.experiment_history_loaded:
        if EXPERIMENTS_PATH.exists():
            try:
                history_df = pd.read_csv(EXPERIMENTS_PATH)
                st.session_state.query_history = history_df.to_dict("records")
            except Exception as error:
                st.warning(f"Could not load experiment history: {error}")
        st.session_state.experiment_history_loaded = True


def save_experiment_history():
    """Persist all recorded experiments to a CSV file."""
    history_df = pd.DataFrame(st.session_state.query_history)
    temporary_path = EXPERIMENTS_PATH.with_suffix(".tmp")
    history_df.to_csv(temporary_path, index=False, encoding="utf-8-sig")
    temporary_path.replace(EXPERIMENTS_PATH)


def load_saved_documents():

    for file_path in UPLOAD_DIR.iterdir():

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in [".pdf", ".txt", ".docx"]:
            continue

        try:
            file_bytes = file_path.read_bytes()

            text = extract_document(
                file_path.name,
                file_bytes
            )

            document_id = str(uuid.uuid4())

            chunks = chunk_text(
                text=text,
                document_id=document_id,
                document_name=file_path.name,
                chunk_size=st.session_state.chunk_size,
                overlap=st.session_state.chunk_overlap
            )

            st.session_state.documents[document_id] = {
                "document_id": document_id,
                "filename": file_path.name,
                "text": text,
                "chunks": chunks,
                "file_path": str(file_path),
                "size": len(file_bytes)
            }

        except Exception as error:
            st.warning(
                f"Could not load {file_path.name}: {error}"
            )

    refresh_all_chunks()


def refresh_all_chunks():

    all_chunks = []

    for document in st.session_state.documents.values():
        all_chunks.extend(document["chunks"])

    st.session_state.chunks = all_chunks


def clear_vector_store():

    if INDEX_PATH.exists():
        INDEX_PATH.unlink()

    if METADATA_PATH.exists():
        METADATA_PATH.unlink()

    st.session_state.index = None
    st.session_state.metadata = []


def invalidate_vector_store():

    clear_vector_store()
    st.session_state.last_simulation = None


initialize_session_state()


# ============================================================
# 3. MODEL LOADING
# ============================================================

@st.cache_resource
def get_embedding_model():

    return load_embedding_model()


# ============================================================
# 4. GENERAL FUNCTIONS
# ============================================================

def format_time(seconds):

    return f"{seconds:.4f} seconds"


def get_total_characters():

    return sum(
        len(document["text"])
        for document in st.session_state.documents.values()
    )


def get_document_count():

    return len(st.session_state.documents)


def get_chunk_count():

    return len(st.session_state.chunks)


def build_context(results):

    return "\n\n".join(
        result["text"]
        for result in results
    )


def calculate_keyword_precision(retrieved_chunks, relevant_keywords, top_k):
    """Estimate Precision@K by matching expected keywords in retrieved chunks.

    This is a keyword-based proxy for relevance, not a human-annotated
    relevance judgment. Precision@K uses K as its denominator.
    """
    if top_k <= 0:
        raise ValueError("Top-K must be positive.")

    keywords = [
        str(keyword).strip().casefold()
        for keyword in relevant_keywords
        if str(keyword).strip()
    ]
    if not keywords:
        raise ValueError("Each evaluation question needs relevant keywords.")

    evaluated = []
    relevant_count = 0

    for chunk in retrieved_chunks[:top_k]:
        chunk_text = str(chunk.get("text", "")).casefold()
        matched = [keyword for keyword in keywords if keyword in chunk_text]
        is_relevant = bool(matched)
        relevant_count += int(is_relevant)

        evaluated.append({
            "document": chunk.get("document_name", "Unknown"),
            "chunk_index": chunk.get("chunk_index", "Unknown"),
            "relevant_by_keyword": is_relevant,
            "matched_keywords": ", ".join(matched)
        })

    return {
        "precision_at_k": relevant_count / top_k,
        "relevant_chunks": relevant_count,
        "retrieved_chunks": len(retrieved_chunks[:top_k]),
        "evaluated_chunks": evaluated
    }


def run_retrieval_evaluation(top_k=5, similarity_threshold=0.20):
    """Run the evaluation questions against the current FAISS index."""
    if st.session_state.index is None or st.session_state.index.ntotal == 0:
        raise ValueError("Build the vector database before evaluating retrieval.")

    if not EVALUATION_QUESTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {EVALUATION_QUESTIONS_PATH}"
        )

    with EVALUATION_QUESTIONS_PATH.open("r", encoding="utf-8") as file:
        evaluation_questions = json.load(file)

    if not isinstance(evaluation_questions, list) or not evaluation_questions:
        raise ValueError("The evaluation JSON must contain a non-empty list.")

    model = get_embedding_model()
    rows = []
    details = []

    for item in evaluation_questions:
        question = str(item.get("question", "")).strip()
        keywords = item.get("relevant_keywords", [])
        if not question or not isinstance(keywords, list) or not keywords:
            raise ValueError(
                "Every evaluation item must contain a question and relevant_keywords list."
            )

        retrieval = retrieve_documents(
            query=question,
            index=st.session_state.index,
            metadata=st.session_state.metadata,
            top_k=top_k,
            model=model,
            similarity_threshold=similarity_threshold
        )

        metric = calculate_keyword_precision(
            retrieval["results"], keywords, top_k
        )

        rows.append({
            "Question": question,
            "Retrieved chunks": metric["retrieved_chunks"],
            "Relevant chunks (keyword match)": metric["relevant_chunks"],
            "Precision@K": metric["precision_at_k"],
            "Embedding time (s)": retrieval.get("embedding_time", 0),
            "Search time (s)": retrieval.get("search_time", 0)
        })
        details.append({
            "question": question,
            "precision": metric["precision_at_k"],
            "chunks": metric["evaluated_chunks"]
        })

    return rows, details


def run_rag_pipeline(question, top_k=5, similarity_threshold=0.30):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    if st.session_state.index is None:
        raise ValueError(
            "The vector database is not ready. "
            "Generate embeddings first."
        )

    index = st.session_state.index
    metadata = st.session_state.metadata

    model = get_embedding_model()

    # STAGE 1 + 2: QUERY EMBEDDING AND RETRIEVAL

    retrieval = retrieve_documents(
        query=question,
        index=index,
        metadata=metadata,
        top_k=top_k,
        model=model,
        similarity_threshold=similarity_threshold
    )

    results = retrieval["results"]

    # STAGE 3: CONTEXT CONSTRUCTION

    context_start = time.perf_counter()

    context = build_context(results)

    context_time = time.perf_counter() - context_start

    # STAGE 4: LLM GENERATION
    # Do not call the LLM when the threshold rejects every chunk.

    if not results:
        answer = "I cannot find the answer in the provided documents. " \
                 "No retrieved chunks met the similarity threshold."
        generation_time = 0
        model_name = "Not called — no relevant chunks"
    else:
        generation = generate_answer(
            question=question,
            context=context
        )

        if isinstance(generation, dict):
            answer = generation.get("answer", "")
            generation_time = generation.get(
                "generation_time", 0
            )
            model_name = generation.get(
                "model", "Unknown"
            )
        else:
            answer = str(generation)
            generation_time = 0
            model_name = "Unknown"

    embedding_time = retrieval.get("embedding_time", 0)
    search_time = retrieval.get("search_time", 0)
    retrieval_time = retrieval.get(
        "retrieval_time",
        embedding_time + search_time
    )

    total_time = (
        embedding_time
        + search_time
        + context_time
        + generation_time
    )

    result = {
        "question": question,
        "answer": answer,
        "sources": results,
        "context": context,
        "query_embedding": retrieval["query_embedding"],
        "embedding_time": embedding_time,
        "search_time": search_time,
        "retrieval_time": retrieval_time,
        "context_time": context_time,
        "generation_time": generation_time,
        "total_time": total_time,
        "model": model_name,
        "top_k": top_k,
        "similarity_threshold": similarity_threshold
    }

    st.session_state.last_simulation = result

    experiment = {
        "experiment_id": len(st.session_state.query_history) + 1,
        "date_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "retrieved_chunks": len(results),
        "max_similarity": (
            max((item.get("similarity", 0) for item in results), default=None)
        ),
        "model": model_name,
        "embedding_time": embedding_time,
        "search_time": search_time,
        "retrieval_time": retrieval_time,
        "context_time": context_time,
        "generation_time": generation_time,
        "total_time": total_time,
        "answer": answer
    }

    st.session_state.query_history.append(experiment)
    save_experiment_history()

    return result


def show_sources(sources):

    if not sources:
        st.info("No sources were retrieved.")
        return

    for source in sources:

        with st.expander(
            f"Rank {source.get('rank', '?')} — "
            f"{source['document_name']} "
            f"(Similarity: {source['similarity']:.4f})"
        ):

            st.write(source["text"])

            st.caption(
                f"Chunk number: {source['chunk_index']}"
            )

            st.caption(
                f"Characters: {source['character_count']}"
            )


def show_pipeline_metrics(result):

    st.subheader("Pipeline execution time")

    columns = st.columns(5)

    columns[0].metric(
        "Query embedding",
        format_time(result["embedding_time"])
    )

    columns[1].metric(
        "Similarity search",
        format_time(result["search_time"])
    )

    columns[2].metric(
        "Context construction",
        format_time(result["context_time"])
    )

    columns[3].metric(
        "LLM generation",
        format_time(result["generation_time"])
    )

    columns[4].metric(
        "Total time",
        format_time(result["total_time"])
    )

    chart_data = pd.DataFrame({
        "Stage": [
            "Query embedding",
            "Similarity search",
            "Context construction",
            "LLM generation"
        ],
        "Time (seconds)": [
            result["embedding_time"],
            result["search_time"],
            result["context_time"],
            result["generation_time"]
        ]
    })

    fig = px.bar(
        chart_data,
        x="Stage",
        y="Time (seconds)",
        title="Execution time by RAG stage",
        text_auto=".4f"
    )

    st.plotly_chart(fig, use_container_width=True)


def show_retrieval_table(results):

    if not results:
        st.info("No retrieval results.")
        return

    rows = []

    for result in results:

        rows.append({
            "Rank": result.get("rank"),
            "Document": result["document_name"],
            "Chunk": result["chunk_index"],
            "Similarity": round(result["similarity"], 4),
            "Characters": result["character_count"]
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )


def show_all_similarity_scores(result):

    index = st.session_state.index

    if index is None or index.ntotal == 0:
        return

    query_vector = np.asarray(
        result["query_embedding"],
        dtype=np.float32
    ).reshape(1, -1).copy()

    faiss.normalize_L2(query_vector)

    scores, indices = index.search(
        query_vector,
        index.ntotal
    )

    rows = []

    selected_chunk_ids = {
        source["chunk_id"]
        for source in result["sources"]
    }

    for score, position in zip(scores[0], indices[0]):

        if position < 0:
            continue

        item = st.session_state.metadata[int(position)]

        rows.append({
            "Document": item["document_name"],
            "Chunk": item["chunk_index"],
            "Similarity score": round(float(score), 4),
            "Selected in Top-K": (
                "Yes"
                if item["chunk_id"] in selected_chunk_ids
                else "No"
            )
        })

    st.subheader("Similarity scores for all chunks")

    st.caption(
        "The table shows how similar every stored chunk is "
        "to the question. Top-K selects the initial candidates; "
        "the similarity threshold filters out weaker matches "
        "before context construction."
    )

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🧠 RAG Simulation")

st.sidebar.caption(
    "Retrieval-Augmented Generation — Simulation System"
)

pages = [
    "Dashboard",
    "Document Management",
    "Chunking Simulation",
    "Embedding Generation",
    "Vector Database",
    "Advanced Retrieval",
    "RAG Pipeline Simulation",
    "Chat Interface",
    "Performance Evaluation"
]

selected_page = st.sidebar.selectbox(
    "Navigate",
    pages
)

st.sidebar.divider()

st.sidebar.subheader("System status")

st.sidebar.metric(
    "Documents",
    get_document_count()
)

st.sidebar.metric(
    "Text chunks",
    get_chunk_count()
)

database_ready = (
    st.session_state.index is not None
    and st.session_state.index.ntotal > 0
)

st.sidebar.write(
    "Vector database:",
    "🟢 Ready" if database_ready else "🔴 Not ready"
)

st.sidebar.caption(
    f"Embedding model: {MODEL_NAME}"
)

st.sidebar.caption(
    "LLM: qwen2.5:3b"
)


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================

if selected_page == "Dashboard":

    st.title("🧠 RAG Simulation Dashboard")

    st.write(
        "Welcome to the Retrieval-Augmented Generation "
        "simulation system. This application demonstrates "
        "how documents are processed, converted into vectors, "
        "retrieved, and used by a language model to generate answers."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Documents",
        get_document_count()
    )

    col2.metric(
        "Total chunks",
        get_chunk_count()
    )

    col3.metric(
        "Total characters",
        f"{get_total_characters():,}"
    )

    col4.metric(
        "Vector database",
        "Ready" if database_ready else "Not ready"
    )

    st.divider()

    st.subheader("RAG architecture")

    stages = [
        ("1", "Document ingestion", "Upload PDF, TXT or DOCX documents."),
        ("2", "Text extraction", "Extract readable text from documents."),
        ("3", "Chunking", "Divide text into smaller overlapping pieces."),
        ("4", "Embedding generation", "Convert chunks into numerical vectors."),
        ("5", "Vector database", "Store vectors using FAISS."),
        ("6", "Retrieval", "Find the most relevant chunks."),
        ("7", "Context construction", "Combine retrieved chunks."),
        ("8", "LLM generation", "Generate an answer using Ollama.")
    ]

    for number, name, description in stages:

        with st.container(border=True):

            col_a, col_b = st.columns([1, 8])

            col_a.markdown(f"### {number}")

            col_b.markdown(f"**{name}**")

            col_b.write(description)

    st.divider()

    st.subheader("How to use the application")

    st.markdown("""
    1. Upload documents in **Document Management**.
    2. Explore how documents are divided in **Chunking Simulation**.
    3. Generate embeddings in **Embedding Generation**.
    4. Inspect the FAISS index in **Vector Database**.
    5. Test Top-K retrieval in **Advanced Retrieval**.
    6. Observe the complete process in **RAG Pipeline Simulation**.
    7. Ask questions in **Chat Interface**.
    8. Compare execution times in **Performance Evaluation**.
    """)


# ============================================================
# PAGE 2: DOCUMENT MANAGEMENT
# ============================================================

elif selected_page == "Document Management":

    st.title("📁 Document Management")

    st.write(
        "Upload documents and extract their text before "
        "processing them through the RAG system."
    )

    uploaded_files = st.file_uploader(
        "Upload PDF, TXT or DOCX documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    if st.button(
        "Process uploaded documents",
        type="primary"
    ):

        if not uploaded_files:

            st.warning("Please upload at least one document.")

        else:

            added = 0
            skipped = 0

            progress = st.progress(0)

            for i, uploaded_file in enumerate(uploaded_files):

                file_bytes = uploaded_file.getvalue()

                file_hash = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                already_exists = any(
                    document.get("file_hash") == file_hash
                    for document in st.session_state.documents.values()
                )

                if already_exists:
                    skipped += 1
                    progress.progress(
                        (i + 1) / len(uploaded_files)
                    )
                    continue

                try:

                    extracted_text = extract_document(
                        uploaded_file.name,
                        file_bytes
                    )

                    document_id = str(uuid.uuid4())

                    chunks = chunk_text(
                        text=extracted_text,
                        document_id=document_id,
                        document_name=uploaded_file.name,
                        chunk_size=st.session_state.chunk_size,
                        overlap=st.session_state.chunk_overlap
                    )

                    safe_filename = (
                        f"{document_id}_{Path(uploaded_file.name).name}"
                    )

                    file_path = UPLOAD_DIR / safe_filename

                    file_path.write_bytes(file_bytes)

                    st.session_state.documents[document_id] = {
                        "document_id": document_id,
                        "filename": uploaded_file.name,
                        "text": extracted_text,
                        "chunks": chunks,
                        "file_path": str(file_path),
                        "file_hash": file_hash,
                        "size": len(file_bytes)
                    }

                    added += 1

                except Exception as error:

                    st.error(
                        f"Error processing {uploaded_file.name}: {error}"
                    )

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )

            refresh_all_chunks()

            if added > 0:
                invalidate_vector_store()

            st.success(
                f"{added} document(s) processed successfully."
            )

            if skipped:
                st.info(
                    f"{skipped} duplicate document(s) skipped."
                )

    st.divider()

    st.subheader("Uploaded documents")

    if not st.session_state.documents:

        st.info("No documents have been uploaded yet.")

    else:

        for document_id, document in list(
            st.session_state.documents.items()
        ):

            with st.expander(document["filename"]):

                st.write(
                    f"**File size:** {document['size']:,} bytes"
                )

                st.write(
                    f"**Extracted characters:** "
                    f"{len(document['text']):,}"
                )

                st.write(
                    f"**Number of chunks:** "
                    f"{len(document['chunks'])}"
                )

                st.text_area(
                    "Extracted text preview",
                    document["text"][:3000],
                    height=180,
                    key=f"preview_{document_id}"
                )

                if st.button(
                    "Delete document",
                    key=f"delete_{document_id}"
                ):

                    file_path = Path(document["file_path"])

                    if file_path.exists():
                        file_path.unlink()

                    del st.session_state.documents[document_id]

                    refresh_all_chunks()
                    invalidate_vector_store()

                    st.rerun()


# ============================================================
# PAGE 3: CHUNKING SIMULATION
# ============================================================

elif selected_page == "Chunking Simulation":

    st.title("✂️ Text Chunking Simulation")

    st.write(
        "Chunking divides a long document into smaller text "
        "segments. Chunk size and overlap influence retrieval."
    )

    if not st.session_state.documents:

        st.warning(
            "Upload documents first using Document Management."
        )

    else:

        st.subheader("Chunking parameters")

        col1, col2 = st.columns(2)

        with col1:

            chunk_size = st.slider(
                "Chunk size (characters)",
                min_value=100,
                max_value=2000,
                value=st.session_state.chunk_size,
                step=100
            )

        with col2:

            chunk_overlap = st.slider(
                "Chunk overlap (characters)",
                min_value=0,
                max_value=min(500, chunk_size - 1),
                value=min(
                    st.session_state.chunk_overlap,
                    chunk_size - 1
                ),
                step=25
            )

        st.info(
            f"Current configuration: {chunk_size} characters "
            f"per chunk and {chunk_overlap} characters overlap."
        )

        if st.button(
            "Apply chunking configuration",
            type="primary"
        ):

            st.session_state.chunk_size = chunk_size
            st.session_state.chunk_overlap = chunk_overlap

            for document in st.session_state.documents.values():

                document["chunks"] = chunk_text(
                    text=document["text"],
                    document_id=document["document_id"],
                    document_name=document["filename"],
                    chunk_size=chunk_size,
                    overlap=chunk_overlap
                )

            refresh_all_chunks()
            invalidate_vector_store()

            st.success("Chunking completed.")

        st.divider()

        st.subheader("Chunking results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Documents",
            get_document_count()
        )

        col2.metric(
            "Total chunks",
            get_chunk_count()
        )

        col3.metric(
            "Average chunk size",
            (
                round(
                    np.mean([
                        chunk["character_count"]
                        for chunk in st.session_state.chunks
                    ])
                )
                if st.session_state.chunks
                else 0
            )
        )

        if st.session_state.chunks:

            selected_document = st.selectbox(
                "Select a document",
                list(st.session_state.documents.keys()),
                format_func=lambda document_id: (
                    st.session_state.documents[document_id]["filename"]
                )
            )

            selected_chunks = st.session_state.documents[
                selected_document
            ]["chunks"]

            st.write(
                f"Number of chunks: **{len(selected_chunks)}**"
            )

            for chunk in selected_chunks:

                with st.expander(
                    f"Chunk {chunk['chunk_index'] + 1} "
                    f"— {chunk['character_count']} characters"
                ):

                    st.write(chunk["text"])

                    st.caption(
                        f"Start: {chunk['start_char']} | "
                        f"End: {chunk['end_char']}"
                    )


# ============================================================
# PAGE 4: EMBEDDING GENERATION
# ============================================================

elif selected_page == "Embedding Generation":

    st.title("🔢 Embedding Generation")

    st.write(
        "Embeddings convert text into numerical vectors. "
        "These vectors allow the system to compare semantic meaning."
    )

    st.info(
        f"Embedding model: {MODEL_NAME}"
    )

    if not st.session_state.chunks:

        st.warning(
            "There are no chunks to embed. Upload documents first."
        )

    else:

        st.metric(
            "Chunks ready for embedding",
            get_chunk_count()
        )

        if st.button(
            "Generate embeddings and build vector database",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Loading embedding model and generating vectors..."
                ):

                    start_time = time.perf_counter()

                    model = get_embedding_model()

                    texts = [
                        chunk["text"]
                        for chunk in st.session_state.chunks
                    ]

                    embeddings = generate_embeddings(
                        model,
                        texts
                    )

                    index, metadata = create_faiss_index(
                        embeddings,
                        st.session_state.chunks
                    )

                    save_vector_store(
                        index,
                        metadata
                    )

                    st.session_state.index = index
                    st.session_state.metadata = metadata

                    elapsed = (
                        time.perf_counter() - start_time
                    )

                    st.session_state.embedding_generation_time = elapsed

                st.success(
                    "Embeddings generated and FAISS database created."
                )

                st.metric(
                    "Generation time",
                    format_time(elapsed)
                )

                st.metric(
                    "Vector dimension",
                    embeddings.shape[1]
                )

                st.metric(
                    "Generated vectors",
                    embeddings.shape[0]
                )

            except Exception as error:

                st.error(
                    f"Embedding generation failed: {error}"
                )

        if st.session_state.index is not None:

            st.divider()

            st.subheader("Embedding information")

            st.write(
                f"**Vector count:** {st.session_state.index.ntotal}"
            )

            st.write(
                f"**Vector dimension:** {st.session_state.index.d}"
            )

            st.write(
                "**Similarity method:** Cosine similarity "
                "(implemented using normalized vectors and inner product)."
            )


# ============================================================
# PAGE 5: VECTOR DATABASE
# ============================================================

elif selected_page == "Vector Database":

    st.title("🗄️ FAISS Vector Database")

    st.write(
        "FAISS stores the document embeddings and allows "
        "efficient similarity searches."
    )

    if st.button("Load saved vector database"):

        try:

            index, metadata = load_vector_store()

            st.session_state.index = index
            st.session_state.metadata = metadata

            st.success("Vector database loaded successfully.")

        except Exception as error:

            st.error(str(error))

    index = st.session_state.index

    if index is None:

        st.warning(
            "The vector database is not loaded. "
            "Generate embeddings or load the saved database."
        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Stored vectors",
            index.ntotal
        )

        col2.metric(
            "Vector dimension",
            index.d
        )

        col3.metric(
            "Index type",
            type(index).__name__
        )

        st.divider()

        st.subheader("Database files")

        st.write(
            f"FAISS index: `{INDEX_PATH}`"
        )

        st.write(
            f"Metadata file: `{METADATA_PATH}`"
        )

        st.write(
            f"Metadata entries: {len(st.session_state.metadata)}"
        )

        if st.session_state.metadata:

            st.subheader("Stored chunk metadata")

            metadata_table = []

            for item in st.session_state.metadata:

                metadata_table.append({
                    "Document": item["document_name"],
                    "Chunk": item["chunk_index"],
                    "Characters": item["character_count"],
                    "Chunk ID": item["chunk_id"]
                })

            st.dataframe(
                pd.DataFrame(metadata_table),
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# PAGE 6: ADVANCED RETRIEVAL
# ============================================================

elif selected_page == "Advanced Retrieval":

    st.title("🔍 Advanced Retrieval Simulation")

    st.write(
        "Test how the retriever finds the most relevant chunks "
        "for a user query."
    )

    if st.session_state.index is None:

        st.warning(
            "Build or load the vector database first."
        )

    else:

        question = st.text_area(
            "Enter your query",
            placeholder="Example: What is artificial intelligence?"
        )

        top_k = st.slider(
            "Top-K",
            min_value=1,
            max_value=min(
                10,
                st.session_state.index.ntotal
            ),
            value=min(
                3,
                st.session_state.index.ntotal
            )
        )

        similarity_threshold = st.slider(
            "Similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.30,
            step=0.05,
            help="Chunks below this similarity score are rejected."
        )

        if st.button(
            "Run retrieval",
            type="primary"
        ):

            try:

                with st.spinner("Searching the vector database..."):

                    retrieval = retrieve_documents(
                        query=question,
                        index=st.session_state.index,
                        metadata=st.session_state.metadata,
                        top_k=top_k,
                        model=get_embedding_model(),
                        similarity_threshold=similarity_threshold
                    )

                st.success("Retrieval completed.")
                st.write(
                    f"Similarity threshold: **{similarity_threshold:.2f}**"
                )
                st.write(
                    f"Chunks accepted: **{retrieval['retrieved_count']}** "
                    f"out of Top-{top_k} candidates."
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Query embedding",
                    format_time(retrieval["embedding_time"])
                )

                col2.metric(
                    "Similarity search",
                    format_time(retrieval["search_time"])
                )

                col3.metric(
                    "Total retrieval time",
                    format_time(retrieval["retrieval_time"])
                )

                st.subheader("Retrieved chunks")

                show_retrieval_table(retrieval["results"])

                show_sources(retrieval["results"])

            except Exception as error:

                st.error(str(error))


# ============================================================
# PAGE 7: RAG PIPELINE SIMULATION
# ============================================================

elif selected_page == "RAG Pipeline Simulation":

    st.title("⚙️ Complete RAG Pipeline Simulation")

    st.write(
        "This page simulates the complete RAG process, "
        "from query embedding to final answer generation."
    )

    st.markdown("""
    **Pipeline stages**

    1. User submits a question.
    2. The question is converted into an embedding.
    3. FAISS searches for similar document vectors.
    4. The Top-K candidate chunks are selected.
    5. A similarity threshold filters weak matches.
    6. Accepted chunks are combined into context.
    7. The LLM generates an answer using that context.
    """)

    st.divider()

    if st.session_state.index is None:

        st.warning(
            "Build or load the vector database before running "
            "the simulation."
        )

    else:

        question = st.text_area(
            "Simulation question",
            placeholder="Ask a question about your uploaded documents."
        )

        top_k = st.slider(
            "Number of retrieved chunks (Top-K)",
            min_value=1,
            max_value=min(
                10,
                st.session_state.index.ntotal
            ),
            value=min(
                3,
                st.session_state.index.ntotal
            ),
            key="simulation_top_k"
        )

        similarity_threshold = st.slider(
            "Similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.30,
            step=0.05,
            key="simulation_similarity_threshold",
            help="Chunks below this similarity score are rejected before context construction."
        )

        if st.button(
            "▶ Run RAG simulation",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Executing the RAG pipeline..."
                ):

                    result = run_rag_pipeline(
                        question,
                        top_k,
                        similarity_threshold
                    )

                st.success("RAG simulation completed.")

                st.divider()

                st.subheader("Stage 1 — Query")

                st.write(result["question"])

                st.subheader("Stage 2 — Query embedding")

                st.write(
                    f"Embedding dimension: "
                    f"{len(result['query_embedding'])}"
                )

                st.write(
                    f"Execution time: "
                    f"{format_time(result['embedding_time'])}"
                )

                st.subheader("Stage 3 — Similarity search")

                st.write(
                    f"Search time: "
                    f"{format_time(result['search_time'])}"
                )

                st.write(
                    f"Similarity threshold: "
                    f"{result['similarity_threshold']:.2f}"
                )

                st.write(
                    f"Number of retrieved chunks: "
                    f"{len(result['sources'])}"
                )

                show_retrieval_table(result["sources"])

                show_all_similarity_scores(result)

                st.subheader("Stage 4 — Context construction")

                st.write(
                    f"Context construction time: "
                    f"{format_time(result['context_time'])}"
                )

                st.text_area(
                    "Context sent to the LLM",
                    result["context"],
                    height=250,
                    disabled=True
                )

                st.subheader("Stage 5 — LLM generation")

                st.write(
                    f"Model: {result['model']}"
                )

                st.write(
                    f"Generation time: "
                    f"{format_time(result['generation_time'])}"
                )

                st.markdown("### Generated answer")

                st.success(result["answer"])

                st.divider()

                show_pipeline_metrics(result)

                st.subheader("Retrieved source documents")

                show_sources(result["sources"])

            except Exception as error:

                st.error(
                    f"Pipeline simulation failed: {error}"
                )


# ============================================================
# PAGE 8: CHAT INTERFACE
# ============================================================

elif selected_page == "Chat Interface":

    st.title("💬 RAG Chat Interface")

    st.write(
        "Ask questions about your uploaded documents. "
        "The system retrieves relevant information before "
        "generating an answer."
    )

    if st.session_state.index is None:

        st.warning(
            "Build or load the vector database first."
        )

    else:

        top_k = st.slider(
            "Number of context chunks (Top-K)",
            min_value=1,
            max_value=min(
                10,
                st.session_state.index.ntotal
            ),
            value=min(
                3,
                st.session_state.index.ntotal
            ),
            key="chat_top_k"
        )

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message["role"] == "assistant":

                    st.caption(
                        f"Response time: "
                        f"{format_time(message['total_time'])}"
                    )

        user_question = st.chat_input(
            "Ask a question about your documents..."
        )

        if user_question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": user_question
            })

            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):

                try:

                    with st.spinner("Thinking..."):

                        result = run_rag_pipeline(
                            user_question,
                            top_k
                        )

                    st.markdown(result["answer"])

                    st.caption(
                        f"Response time: "
                        f"{format_time(result['total_time'])}"
                    )

                    with st.expander("Retrieved sources"):

                        show_sources(result["sources"])

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "total_time": result["total_time"]
                    })

                except Exception as error:

                    st.error(str(error))

        if st.button("Clear chat history"):

            st.session_state.chat_history = []
            st.rerun()


# ============================================================
# PAGE 9: PERFORMANCE EVALUATION
# ============================================================

elif selected_page == "Performance Evaluation":

    st.title("📊 Performance Evaluation")

    st.write(
        "Review saved RAG experiments and compare retrieval settings, "
        "answer generation time, and the number of retrieved chunks."
    )

    history = st.session_state.query_history

    if not history:
        st.info(
            "No experiments have been recorded yet. Run a query in "
            "RAG Pipeline Simulation or Chat Interface."
        )
    else:
        df = pd.DataFrame(history)

        # Keep older CSV records compatible with the current table.
        defaults = {
            "experiment_id": None,
            "date_time": "",
            "retrieved_chunks": 0,
            "max_similarity": None,
            "model": "Unknown",
            "answer": ""
        }
        for column, default_value in defaults.items():
            if column not in df.columns:
                df[column] = default_value

        numeric_columns = [
            "embedding_time", "search_time", "retrieval_time",
            "context_time", "generation_time", "total_time",
            "top_k", "similarity_threshold", "retrieved_chunks"
        ]
        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

        st.subheader("Overall statistics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Experiments", len(df))
        col2.metric("Average total time", format_time(df["total_time"].mean()))
        col3.metric("Average retrieval time", format_time(df["retrieval_time"].mean()))
        col4.metric("Average retrieved chunks", f"{df['retrieved_chunks'].mean():.2f}")

        st.divider()
        st.subheader("Saved experiment history")

        visible_columns = [
            "experiment_id", "date_time", "question", "top_k",
            "similarity_threshold", "retrieved_chunks", "max_similarity",
            "model", "embedding_time", "search_time", "context_time",
            "generation_time", "total_time"
        ]
        visible_columns = [column for column in visible_columns if column in df.columns]
        display_df = df[visible_columns].copy()

        for column in [
            "embedding_time", "search_time", "retrieval_time",
            "context_time", "generation_time", "total_time", "max_similarity"
        ]:
            if column in display_df.columns:
                display_df[column] = display_df[column].round(4)

        st.dataframe(display_df, use_container_width=True, hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇ Download experiment history (CSV)",
            data=csv_bytes,
            file_name="rag_experiment_history.csv",
            mime="text/csv"
        )

        st.divider()
        st.subheader("Execution time by pipeline stage")
        timing_df = pd.DataFrame({
            "Stage": [
                "Query embedding", "Similarity search",
                "Context construction", "LLM generation"
            ],
            "Average time (seconds)": [
                df["embedding_time"].mean(),
                df["search_time"].mean(),
                df["context_time"].mean(),
                df["generation_time"].mean()
            ]
        })
        fig = px.bar(
            timing_df, x="Stage", y="Average time (seconds)",
            title="Average execution time by RAG stage", text_auto=".4f"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Total execution time per experiment")
        plot_df = df.copy()
        plot_df["Experiment"] = plot_df["experiment_id"].fillna(
            pd.Series(range(1, len(plot_df) + 1), index=plot_df.index)
        ).astype(str)
        fig2 = px.line(
            plot_df, x="Experiment", y="total_time", markers=True,
            title="RAG total execution time",
            labels={"total_time": "Total time (seconds)"}
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Effect of similarity threshold")
        threshold_df = (
            df.groupby("similarity_threshold", as_index=False)
            .agg(
                average_retrieved_chunks=("retrieved_chunks", "mean"),
                average_total_time=("total_time", "mean")
            )
            .sort_values("similarity_threshold")
        )
        fig3 = px.bar(
            threshold_df, x="similarity_threshold",
            y="average_retrieved_chunks",
            title="Average number of retrieved chunks by threshold",
            labels={
                "similarity_threshold": "Similarity threshold",
                "average_retrieved_chunks": "Average retrieved chunks"
            }, text_auto=".2f"
        )
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Experiment answers")
        for _, row in df.iterrows():
            label = (
                f"Experiment {row.get('experiment_id', '')} — "
                f"{str(row.get('question', ''))[:90]}"
            )
            with st.expander(label):
                st.write("**Threshold:**", row.get("similarity_threshold", "N/A"))
                st.write("**Retrieved chunks:**", row.get("retrieved_chunks", "N/A"))
                st.write("**Model:**", row.get("model", "Unknown"))
                st.write("**Answer:**")
                st.write(row.get("answer", ""))

        st.caption(
            "These measurements describe execution and retrieval behavior. "
            "They do not automatically establish answer accuracy, precision, "
            "or recall; those require labeled evaluation questions and expected answers."
        )

        if st.button("🗑 Clear experiment history", type="secondary"):
            st.session_state.query_history = []
            st.session_state.last_simulation = None
            if EXPERIMENTS_PATH.exists():
                EXPERIMENTS_PATH.unlink()
            st.success("Experiment history cleared.")
            st.rerun()

    # Retrieval quality evaluation using the project's JSON benchmark.
    st.divider()
    st.subheader("Retrieval quality evaluation")
    st.write(
        "Run the questions in evaluation_questions.json against the FAISS index. "
        "A retrieved chunk is provisionally labelled relevant when it contains "
        "at least one expected keyword."
    )
    st.warning(
        "This is an approximate keyword-based Precision@K. For a rigorous "
        "evaluation, manually label relevant chunks and calculate metrics "
        "from those labels."
    )

    eval_col1, eval_col2 = st.columns(2)
    with eval_col1:
        evaluation_top_k = st.number_input(
            "Evaluation Top-K", min_value=1, max_value=20, value=5, step=1
        )
    with eval_col2:
        evaluation_threshold = st.slider(
            "Evaluation similarity threshold",
            min_value=0.0, max_value=1.0, value=0.20, step=0.05
        )

    if st.button("Run retrieval quality evaluation", type="primary"):
        try:
            with st.spinner("Evaluating retrieval questions..."):
                evaluation_rows, evaluation_details = run_retrieval_evaluation(
                    top_k=int(evaluation_top_k),
                    similarity_threshold=float(evaluation_threshold)
                )
            st.session_state.retrieval_evaluation_results = {
                "rows": evaluation_rows,
                "details": evaluation_details,
                "top_k": int(evaluation_top_k),
                "threshold": float(evaluation_threshold)
            }
            st.success("Retrieval evaluation completed.")
        except Exception as error:
            st.error(f"Evaluation failed: {error}")

    saved_evaluation = st.session_state.retrieval_evaluation_results
    if saved_evaluation:
        evaluation_df = pd.DataFrame(saved_evaluation["rows"])
        average_precision = evaluation_df["Precision@K"].mean()

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Evaluation questions", len(evaluation_df))
        metric_col2.metric("Average Precision@K", f"{average_precision:.3f}")
        metric_col3.metric(
            "Top-K / Threshold",
            f"{saved_evaluation['top_k']} / {saved_evaluation['threshold']:.2f}"
        )

        st.dataframe(
            evaluation_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        precision_chart = px.bar(
            evaluation_df,
            x="Question",
            y="Precision@K",
            title="Keyword-based Precision@K by evaluation question",
            range_y=[0, 1],
            text_auto=".3f"
        )
        st.plotly_chart(precision_chart, use_container_width=True)

        with st.expander("Inspect chunk-level keyword matches"):
            for detail in saved_evaluation["details"]:
                st.markdown(f"**{detail['question']}**")
                if not detail["chunks"]:
                    st.write("No chunks were retrieved.")
                else:
                    st.dataframe(
                        pd.DataFrame(detail["chunks"]),
                        use_container_width=True,
                        hide_index=True
                    )

        evaluation_csv = evaluation_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Download retrieval evaluation (CSV)",
            data=evaluation_csv,
            file_name="rag_retrieval_evaluation.csv",
            mime="text/csv"
        )


# FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "RAG Simulation System | Python + Streamlit + FAISS + Ollama"
)