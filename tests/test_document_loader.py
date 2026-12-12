from app.document_loader import load_and_split_document


def test_text_document_is_split_and_has_source_metadata() -> None:
    text = ("Retrieval augmented generation combines retrieval with language generation. " * 30).encode("utf-8")
    chunks, pages = load_and_split_document("sample.txt", text)

    assert chunks
    assert pages is None
    assert all(chunk.metadata["source"] == "sample.txt" for chunk in chunks)
    assert all("chunk_index" in chunk.metadata for chunk in chunks)


def test_unsupported_file_extension_raises_value_error() -> None:
    try:
        load_and_split_document("malware.exe", b"not a supported document")
    except ValueError as exc:
        assert "Unsupported file type" in str(exc)
    else:
        raise AssertionError("Expected unsupported extension to raise ValueError")
