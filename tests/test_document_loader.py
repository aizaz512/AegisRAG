
from __future__ import annotations

from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from docx import Document as WordDocument

from app import document_loader
from app.document_loader import load_and_split_document


def make_docx() -> bytes:
    """Create a valid in-memory DOCX document."""

    document = WordDocument()
    document.add_paragraph(
        "Retrieval augmented generation combines retrieval "
        "with language generation."
    )

    buffer = BytesIO()
    document.save(buffer)

    return buffer.getvalue()


def make_zip(entries: dict[str, bytes]) -> bytes:
    """Create an in-memory ZIP archive."""

    buffer = BytesIO()

    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)

    return buffer.getvalue()


def mock_pdf_reader(monkeypatch, texts, encrypted=False):
    """Replace PdfReader with a deterministic test implementation."""

    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class FakeReader:
        is_encrypted = encrypted

        def __init__(self):
            self.pages = [FakePage(text) for text in texts]

    monkeypatch.setattr(
        document_loader,
        "PdfReader",
        lambda stream: FakeReader(),
    )


def test_text_document_is_split_and_has_source_metadata():
    text = (
        "Retrieval augmented generation combines retrieval "
        "with language generation. " * 30
    ).encode("utf-8")

    chunks, pages = load_and_split_document("sample.txt", text)

    assert chunks
    assert pages is None

    assert all(
        chunk.metadata["source"] == "sample.txt"
        for chunk in chunks
    )

    assert all(
        "chunk_index" in chunk.metadata
        for chunk in chunks
    )


def test_unsupported_file_extension_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_and_split_document(
            "malware.exe",
            b"not a supported document",
        )


def test_empty_document_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        load_and_split_document("empty.txt", b"")


def test_invalid_pdf_signature_is_rejected():
    with pytest.raises(ValueError, match="PDF signature"):
        load_and_split_document(
            "sample.pdf",
            b"This is not a PDF document.",
        )


def test_valid_pdf_text_is_extracted(monkeypatch):
    mock_pdf_reader(
        monkeypatch,
        ["A valid PDF contains useful document text."],
    )

    chunks, pages = load_and_split_document(
        "sample.pdf",
        b"%PDF-1.7\nmocked PDF",
    )

    assert chunks
    assert pages == 1
    assert chunks[0].metadata["source"] == "sample.pdf"
    assert chunks[0].metadata["page"] == 1


def test_encrypted_pdf_is_rejected(monkeypatch):
    mock_pdf_reader(
        monkeypatch,
        ["Protected content"],
        encrypted=True,
    )

    with pytest.raises(ValueError, match="Password-protected"):
        load_and_split_document(
            "protected.pdf",
            b"%PDF-1.7\nmocked PDF",
        )


def test_pdf_page_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(
        document_loader,
        "MAX_PDF_PAGES",
        1,
    )

    mock_pdf_reader(
        monkeypatch,
        ["First page", "Second page"],
    )

    with pytest.raises(ValueError, match="maximum allowed page count"):
        load_and_split_document(
            "many-pages.pdf",
            b"%PDF-1.7\nmocked PDF",
        )


def test_valid_docx_is_extracted():
    chunks, pages = load_and_split_document(
        "sample.docx",
        make_docx(),
    )

    assert chunks
    assert pages is None
    assert chunks[0].metadata["source"] == "sample.docx"
    assert "retrieval" in chunks[0].page_content.lower()


def test_invalid_docx_signature_is_rejected():
    with pytest.raises(ValueError, match="DOCX signature"):
        load_and_split_document(
            "sample.docx",
            b"Not a DOCX file",
        )


def test_corrupt_docx_archive_is_rejected():
    with pytest.raises(ValueError, match="DOCX archive is invalid"):
        load_and_split_document(
            "sample.docx",
            b"PK\x03\x04corrupt archive",
        )


def test_non_docx_zip_archive_is_rejected():
    archive = make_zip({
        "readme.txt": b"This is not a Word document."
    })

    with pytest.raises(ValueError, match="not a valid DOCX"):
        load_and_split_document(
            "sample.docx",
            archive,
        )


def test_docx_decompressed_size_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(
        document_loader,
        "MAX_DOCX_UNCOMPRESSED_BYTES",
        20,
    )

    archive = make_zip({
        "[Content_Types].xml": b"x" * 30,
        "word/document.xml": b"valid-looking content",
    })

    with pytest.raises(ValueError, match="decompressed size"):
        load_and_split_document(
            "large.docx",
            archive,
        )


def test_invalid_utf8_text_is_rejected():
    with pytest.raises(ValueError, match="UTF-8"):
        load_and_split_document(
            "invalid.txt",
            b"\xff\xfe\xfa",
        )


def test_binary_content_inside_text_file_is_rejected():
    with pytest.raises(ValueError, match="Binary content"):
        load_and_split_document(
            "binary.txt",
            b"hello\x00world",
        )


def test_windows_path_filename_is_sanitized():
    text = b"A simple valid document for testing."

    chunks, _ = load_and_split_document(
        r"C:\fakepath\sample.txt",
        text,
    )

    assert chunks
    assert chunks[0].metadata["source"] == "sample.txt"
