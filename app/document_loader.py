
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}

# Document-processing safety limits.
MAX_PDF_PAGES = 500
MAX_DOCX_ARCHIVE_ENTRIES = 4096
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024

REQUIRED_DOCX_MEMBERS = {
    "[Content_Types].xml",
    "word/document.xml",
}


def _extract_pdf(filename: str, content: bytes) -> list[Document]:
    """Validate and extract a PDF document."""

    if b"%PDF-" not in content[:1024]:
        raise ValueError("The uploaded file does not contain a valid PDF signature.")

    try:
        reader = PdfReader(BytesIO(content))

        if reader.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")

        page_count = len(reader.pages)

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError("The uploaded PDF could not be parsed.") from exc

    if page_count > MAX_PDF_PAGES:
        raise ValueError(
            f"PDF exceeds the maximum allowed page count of {MAX_PDF_PAGES}."
        )

    documents: list[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception as exc:
            raise ValueError(
                f"Could not extract text from PDF page {page_number}."
            ) from exc

        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page_number,
                        "file_type": ".pdf",
                    },
                )
            )

    if not documents:
        raise ValueError(
            "No extractable text was found in this PDF. "
            "It may be scanned; OCR is not enabled in Phase 1."
        )

    return documents


def _validate_docx_container(content: bytes) -> None:
    """Validate DOCX ZIP structure and limit decompressed archive size."""

    if not content.startswith(b"PK\x03\x04"):
        raise ValueError("The uploaded file does not contain a valid DOCX signature.")

    try:
        with ZipFile(BytesIO(content)) as archive:
            entries = archive.infolist()

            if len(entries) > MAX_DOCX_ARCHIVE_ENTRIES:
                raise ValueError("DOCX archive contains too many entries.")

            filenames = {
                entry.filename
                for entry in entries
                if not entry.is_dir()
            }

            if not REQUIRED_DOCX_MEMBERS.issubset(filenames):
                raise ValueError(
                    "The uploaded ZIP file is not a valid DOCX document."
                )

            if any(entry.flag_bits & 0x1 for entry in entries):
                raise ValueError("Encrypted DOCX archives are not supported.")

            total_uncompressed = sum(
                entry.file_size
                for entry in entries
                if not entry.is_dir()
            )

            if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ValueError(
                    "DOCX archive exceeds the permitted decompressed size."
                )

    except ValueError:
        raise

    except (BadZipFile, OSError, RuntimeError) as exc:
        raise ValueError("The uploaded DOCX archive is invalid.") from exc


def _extract_docx(filename: str, content: bytes) -> list[Document]:
    """Validate and extract text from a DOCX document."""

    _validate_docx_container(content)

    try:
        document = DocxDocument(BytesIO(content))
        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        ).strip()

    except Exception as exc:
        raise ValueError("The uploaded DOCX document could not be parsed.") from exc

    if not text:
        raise ValueError("No text was found in this DOCX file.")

    return [
        Document(
            page_content=text,
            metadata={
                "source": filename,
                "file_type": ".docx",
            },
        )
    ]


def _extract_text(
    filename: str,
    content: bytes,
    extension: str,
) -> list[Document]:
    """Extract strictly UTF-8 encoded text or Markdown."""

    try:
        text = content.decode("utf-8-sig", errors="strict").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Text documents must use valid UTF-8 encoding."
        ) from exc

    if "\x00" in text:
        raise ValueError("Binary content is not permitted in text documents.")

    if not text:
        raise ValueError(f"No text was found in this {extension} file.")

    return [
        Document(
            page_content=text,
            metadata={
                "source": filename,
                "file_type": extension,
            },
        )
    ]


def load_and_split_document(
    filename: str,
    content: bytes,
) -> tuple[list[Document], int | None]:
    """
    Validate, extract and split a supported document.

    Supported formats: PDF, TXT, Markdown and DOCX.
    """

    normalized_filename = filename.replace("\\", "/")
    safe_filename = Path(normalized_filename).name

    if not safe_filename or safe_filename in {".", ".."}:
        raise ValueError("A valid filename is required.")

    extension = Path(safe_filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{extension}'. "
            f"Supported extensions: {allowed}."
        )

    if not content:
        raise ValueError("The uploaded file is empty.")

    if extension == ".pdf":
        source_documents = _extract_pdf(safe_filename, content)
        pages_read: int | None = len(source_documents)

    elif extension == ".docx":
        source_documents = _extract_docx(safe_filename, content)
        pages_read = None

    else:
        source_documents = _extract_text(
            safe_filename,
            content,
            extension,
        )
        pages_read = None

    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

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
