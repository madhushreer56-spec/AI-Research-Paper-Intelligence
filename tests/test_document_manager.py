"""
Unit Tests for DocumentManager.

Verifies automatic PDF ingestion, edge-case error handling
(scanned, encrypted, corrupted), and library management.
"""

from unittest.mock import MagicMock
import pytest

from src.document_manager import DocumentManager, ScannedPDFError
from src.pdf_processor import EncryptedPDFError, EmptyPDFError, InvalidPDFError


@pytest.fixture
def mock_dependencies():
    """Create mocks for PDFProcessor, TextChunker, EmbeddingService, and VectorStore."""
    processor = MagicMock()
    chunker = MagicMock()
    embedder = MagicMock()
    vector_store = MagicMock()
    return processor, chunker, embedder, vector_store


def test_ingest_pdf_success(mock_dependencies):
    """Verify successful end-to-end PDF ingestion and status callbacks."""
    processor, chunker, embedder, vector_store = mock_dependencies

    processor.process_and_save_upload.return_value = {
        "doc_id": "doc_test_123",
        "file_path": "/fake/path/test.pdf",
        "total_pages": 5,
        "total_characters": 12000,
        "is_empty": False,
        "pages": [{"page_number": 1, "raw_text": "Sample paper content"}],
    }

    chunker.chunk_pages.return_value = [
        {"chunk_id": "c1", "text": "Sample chunk 1", "page_number": 1}
    ]

    embedder.generate_batch_embeddings.return_value = [[0.1] * 384]

    manager = DocumentManager(
        pdf_processor=processor,
        text_chunker=chunker,
        embedding_service=embedder,
        vector_store=vector_store,
    )

    progress_events = []
    def on_progress(msg, val):
        progress_events.append((msg, val))

    result = manager.ingest_pdf(
        filename="test.pdf",
        file_bytes=b"%PDF-1.4 ...",
        progress_callback=on_progress,
    )

    assert result["document_id"] == "doc_test_123"
    assert result["paper_title"] == "test.pdf"
    assert result["total_chunks"] == 1
    assert result["status"] == "ready"

    # Verify vector store insertion
    vector_store.add_chunks.assert_called_once()
    assert len(progress_events) >= 4


def test_ingest_scanned_pdf_raises_error(mock_dependencies):
    """Verify that image-only / scanned PDFs without a text layer raise ScannedPDFError."""
    processor, chunker, embedder, vector_store = mock_dependencies

    processor.process_and_save_upload.return_value = {
        "doc_id": "doc_scanned_123",
        "total_pages": 10,
        "total_characters": 0,
        "is_empty": True,
        "pages": [{"page_number": 1, "raw_text": ""}],
    }

    manager = DocumentManager(
        pdf_processor=processor,
        text_chunker=chunker,
        embedding_service=embedder,
        vector_store=vector_store,
    )

    with pytest.raises(ScannedPDFError) as exc_info:
        manager.ingest_pdf("scanned_book.pdf", b"%PDF-1.4 ...")

    assert "OCR" in str(exc_info.value)
    assert "scanned document" in str(exc_info.value)


def test_ingest_encrypted_pdf_raises_clear_error(mock_dependencies):
    """Verify that password-protected PDFs raise user-friendly EncryptedPDFError."""
    processor, chunker, embedder, vector_store = mock_dependencies
    processor.process_and_save_upload.side_effect = EncryptedPDFError("Encrypted file")

    manager = DocumentManager(
        pdf_processor=processor,
        text_chunker=chunker,
        embedding_service=embedder,
        vector_store=vector_store,
    )

    with pytest.raises(EncryptedPDFError) as exc_info:
        manager.ingest_pdf("protected.pdf", b"%PDF-1.4 ...")

    assert "password-protected" in str(exc_info.value).lower()


def test_delete_paper(mock_dependencies):
    """Verify paper deletion removes vector embeddings and local files."""
    processor, chunker, embedder, vector_store = mock_dependencies
    vector_store.delete_document.return_value = True
    processor.delete_upload.return_value = True

    manager = DocumentManager(
        pdf_processor=processor,
        text_chunker=chunker,
        embedding_service=embedder,
        vector_store=vector_store,
    )

    res = manager.delete_paper("doc_test_123")
    assert res is True
    vector_store.delete_document.assert_called_once_with("doc_test_123")
    processor.delete_upload.assert_called_once_with("doc_test_123")
