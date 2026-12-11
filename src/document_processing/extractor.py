
from pathlib import Path
from io import BytesIO

from pypdf import PdfReader
from docx import Document


def extract_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file."""

    reader = PdfReader(BytesIO(file_bytes))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append(
                f"[Page {page_number}]\n{text}"
            )

    return "\n\n".join(pages)


def extract_txt(file_bytes: bytes) -> str:
    """Extract text from a TXT file."""

    try:
        return file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return file_bytes.decode("cp1252")


def extract_docx(file_bytes: bytes) -> str:
    """Extract text from a DOCX file."""

    document = Document(BytesIO(file_bytes))

    content = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            content.append(paragraph.text)

    for table in document.tables:
        for row in table.rows:
            content.append(
                " | ".join(cell.text for cell in row.cells)
            )

    return "\n".join(content)


def extract_document(filename: str, file_bytes: bytes) -> str:
    """Select the appropriate extraction method."""

    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        text = extract_pdf(file_bytes)

    elif extension == ".txt":
        text = extract_txt(file_bytes)

    elif extension == ".docx":
        text = extract_docx(file_bytes)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    if not text.strip():
        raise ValueError("The document contains no extractable text.")

    return text
