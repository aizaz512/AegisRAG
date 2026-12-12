from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


def _extract_pdf(filename: str, content: bytes) -> list[Document]:
    reader = PdfReader(BytesIO(content))
    documents: list[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": filename, "page": page_number, "file_type": ".pdf"},
                )
            )

    if not documents:
        raise ValueError(
            "No extractable text was found in this PDF. It may be scanned; OCR is not enabled in Phase 1."
        )
    return documents


def _extract_docx(filename: str, content: bytes) -> list[Document]:
    document = DocxDocument(BytesIO(content))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs).strip()
    if not text:
        raise ValueError("No text was found in this DOCX file.")
    return [Document(page_content=text, metadata={"source": filename, "file_type": ".docx"})]


def _extract_text(filename: str, content: bytes, extension: str) -> list[Document]:
    text = content.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise ValueError(f"No text was found in this {extension} file.")
    return [Document(page_content=text, metadata={"source": filename, "file_type": extension})]


def load_and_split_document(filename: str, content: bytes) -> tuple[list[Document], int | None]:
    """Extract a supported file and split it into retrieval-sized LangChain Documents."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{extension}'. Supported extensions: {allowed}.")
    if not content:
        raise ValueError("The uploaded file is empty.")

    if extension == ".pdf":
        source_documents = _extract_pdf(filename, content)
        pages_read: int | None = len(source_documents)
    elif extension == ".docx":
        source_documents = _extract_docx(filename, content)
        pages_read = None
    else:
        source_documents = _extract_text(filename, content, extension)
        pages_read = None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(source_documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    return chunks, pages_read
