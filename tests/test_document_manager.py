"""
Unit Tests for DocumentManager.

Verifies automatic PDF ingestion, edge-case error handling
(scanned, encrypted, corrupted), library management, document registration,
and integration with summarization.
"""

from unittest.mock import MagicMock
import pytest

from src.document_manager import DocumentManager, ScannedPDFError
from src.pdf_processor import EncryptedPDFError, EmptyPDFError, InvalidPDFError
from src.summarizer import PaperSummarizer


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

    embedder.embed_chunks.side_effect = lambda chunks: [
        {**c, "embedding": [0.1] * 384, "document_id": "doc_test_123"} for c in chunks
    ]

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

    # Verify vector store insertion with chunk dictionary containing embeddings
    vector_store.add_chunks.assert_called_once()
    called_chunks = vector_store.add_chunks.call_args[0][0]
    assert len(called_chunks) == 1
    assert called_chunks[0]["document_id"] == "doc_test_123"
    assert called_chunks[0]["embedding"] == [0.1] * 384
    assert len(progress_events) >= 4


def test_multiple_document_registration(mock_dependencies):
    """Verify that multiple documents can be ingested and registered independently."""
    processor, chunker, embedder, vector_store = mock_dependencies

    # Document 1
    processor.process_and_save_upload.side_effect = [
        {
            "doc_id": "doc_1",
            "file_path": "/path/p1.pdf",
            "total_pages": 3,
            "total_characters": 6000,
            "is_empty": False,
            "pages": [{"page_number": 1, "raw_text": "Content 1"}],
        },
        {
            "doc_id": "doc_2",
            "file_path": "/path/p2.pdf",
            "total_pages": 4,
            "total_characters": 8000,
            "is_empty": False,
            "pages": [{"page_number": 1, "raw_text": "Content 2"}],
        },
    ]

    chunker.chunk_pages.side_effect = [
        [{"chunk_id": "c1_1", "text": "Chunk 1", "page_number": 1}],
        [{"chunk_id": "c2_1", "text": "Chunk 2", "page_number": 1}],
    ]

    embedder.embed_chunks.side_effect = lambda chunks: [
        {**c, "embedding": [0.2] * 384} for c in chunks
    ]

    manager = DocumentManager(
        pdf_processor=processor,
        text_chunker=chunker,
        embedding_service=embedder,
        vector_store=vector_store,
    )

    res1 = manager.ingest_pdf("paper1.pdf", b"pdf1")
    res2 = manager.ingest_pdf("paper2.pdf", b"pdf2")

    assert res1["document_id"] == "doc_1"
    assert res2["document_id"] == "doc_2"
    assert vector_store.add_chunks.call_count == 2


def test_get_indexed_papers(mock_dependencies):
    """Verify get_indexed_papers queries the vector store catalog."""
    processor, chunker, embedder, vector_store = mock_dependencies

    sample_docs = [
        {"document_id": "doc_1", "paper_title": "Paper 1.pdf", "chunk_count": 5},
        {"document_id": "doc_2", "paper_title": "Paper 2.pdf", "chunk_count": 8},
    ]
    vector_store.get_all_documents.return_value = sample_docs

    manager = DocumentManager(
        pdf_processor=processor,
        text_chunker=chunker,
        embedding_service=embedder,
        vector_store=vector_store,
    )

    papers = manager.get_indexed_papers()
    assert len(papers) == 2
    assert papers[0]["document_id"] == "doc_1"
    assert papers[1]["document_id"] == "doc_2"
    vector_store.get_all_documents.assert_called_once()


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
    vector_store.delete_document.return_value = 10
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


def test_summarization_integration_with_ingested_paper():
    """Verify that a document ID produced by ingestion can be retrieved by PaperSummarizer."""
    mock_retriever = MagicMock()
    mock_llm = MagicMock()

    doc_id = "doc_attention_123"
    paper_title = "attention.pdf"

    mock_retriever.vector_store.get_collection_stats.return_value = {
        "documents": [{"document_id": doc_id, "paper_title": paper_title, "chunk_count": 5}]
    }

    mock_retriever.retrieve.return_value = [
        {
            "chunk_id": "c1",
            "document_id": doc_id,
            "paper_title": paper_title,
            "page_number": 2,
            "text": "The Transformer uses multi-head attention.",
            "similarity_score": 0.92,
        }
    ]

    mock_llm.generate.return_value = "The paper proposes multi-head attention."

    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm)
    result = summarizer.summarize_paper(document_id=doc_id, paper_title=paper_title)

    assert result["document_id"] == doc_id
    assert result["paper_title"] == paper_title
    assert "dimensions" in result
    assert "overall_summary" in result
