
import uuid


def chunk_text(
    text: str,
    document_id: str,
    document_name: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> list:

    """
    Divide document text into overlapping chunks.

    Each chunk contains:
    - Unique chunk ID
    - Source document ID
    - Source document name
    - Chunk index
    - Text content
    - Character positions
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be >= 0 and smaller than chunk size."
        )

    if not text or not text.strip():
        return []

    chunks = []

    start = 0
    chunk_index = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        # Prefer ending at a word boundary
        if end < text_length:

            boundary = text.rfind(" ", start, end)

            if boundary > start + chunk_size * 0.5:
                end = boundary

        chunk_content = text[start:end].strip()

        if chunk_content:

            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "document_id": document_id,
                "document_name": document_name,
                "chunk_index": chunk_index,
                "text": chunk_content,
                "start_char": start,
                "end_char": end,
                "character_count": len(chunk_content)
            })

            chunk_index += 1

        if end >= text_length:
            break

        next_start = end - overlap

        # Guarantee progress
        start = max(start + 1, next_start)

    return chunks
