"""
Unit Tests for Phase 3: Text Chunker Module.
Tests sliding-window chunking, overlap integrity, metadata preservation,
and page-level isolation.
"""

import pytest
from src.text_chunker import TextChunker


def test_short_text_single_chunk():
    """Ensure text shorter than chunk_size produces exactly one chunk."""
    chunker = TextChunker(chunk_size=500, chunk_overlap=100)
    text = "Short introductory paragraph about deep learning models."
    chunks = chunker.split_text_into_chunks(text)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_long_text_multi_chunk():
    """Ensure text longer than chunk_size is divided into multiple segments."""
    chunker = TextChunker(chunk_size=150, chunk_overlap=30)
    sentence = "Large language models demonstrate strong in-context learning capabilities. "
    long_text = sentence * 6  # ~450 characters
    chunks = chunker.split_text_into_chunks(long_text)

    assert len(chunks) > 1
    # Verify no chunk exceeds size threshold by an unreasonable margin
    for c in chunks:
        assert len(c) <= 150
        assert len(c) > 0


def test_chunk_overlap_verification():
    """Ensure consecutive chunks share overlapping text."""
    chunker = TextChunker(chunk_size=200, chunk_overlap=50)
    text = (
        "The Attention mechanism allows models to focus on different positions "
        "of the input sequence. Self-attention relates different positions of a single "
        "sequence in order to compute a representation of the sequence. Transformers "
        "replace recurrent layers with multi-head self-attention mechanisms."
    )
    chunks = chunker.split_text_into_chunks(text)
    assert len(chunks) >= 2

    for i in range(len(chunks) - 1):
        curr_chunk = chunks[i]
        next_chunk = chunks[i + 1]

        # Check if words from the end of curr_chunk appear near the start of next_chunk
        curr_words = curr_chunk.split()[-3:]  # last 3 words
        shared_snippet = " ".join(curr_words)

        assert any(word in next_chunk for word in curr_words), (
            f"Expected overlap between Chunk {i} and Chunk {i+1}. "
            f"Chunk {i} tail: '{curr_chunk[-50:]}', Chunk {i+1} head: '{next_chunk[:50]}'"
        )


def test_no_empty_chunks():
    """Ensure whitespace or empty input produces zero chunks."""
    chunker = TextChunker(chunk_size=500, chunk_overlap=100)
    assert chunker.split_text_into_chunks("") == []
    assert chunker.split_text_into_chunks("   \n\n\t  ") == []


def test_invalid_parameters():
    """Ensure invalid chunk_size or chunk_overlap raises ValueError."""
    with pytest.raises(ValueError, match="strictly less than chunk_size"):
        TextChunker(chunk_size=200, chunk_overlap=200)

    with pytest.raises(ValueError, match="strictly less than chunk_size"):
        TextChunker(chunk_size=200, chunk_overlap=250)

    with pytest.raises(ValueError, match="greater than zero"):
        TextChunker(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="cannot be negative"):
        TextChunker(chunk_size=100, chunk_overlap=-10)


def test_chunk_page_metadata():
    """Ensure chunk_page generates correct metadata fields."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    page_dict = {
        "page_number": 3,
        "text": "This is page three of the research paper describing the empirical evaluation. "
                "The benchmarks demonstrate a 15% increase in throughput.",
    }
    chunks = chunker.chunk_page(
        page_dict=page_dict,
        document_id="doc_paper_123",
        paper_title="attention.pdf",
    )

    assert len(chunks) >= 2
    for idx, c in enumerate(chunks, start=1):
        assert c["chunk_id"] == f"doc_paper_123_p3_c{idx}"
        assert c["document_id"] == "doc_paper_123"
        assert c["paper_title"] == "attention.pdf"
        assert c["page_number"] == 3
        assert c["chunk_index"] == idx
        assert c["character_count"] == len(c["text"])
        assert len(c["text"]) > 0


def test_chunk_document_page_isolation():
    """
    Ensure pages are chunked independently without bleeding content across pages.
    """
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    doc_data = {
        "doc_id": "doc_test_abc",
        "filename": "study.pdf",
        "pages": [
            {"page_number": 1, "text": "Content of Page 1 regarding background."},
            {"page_number": 2, "text": "Content of Page 2 regarding mathematical proof."},
        ],
    }

    all_chunks = chunker.chunk_document(doc_data)

    p1_chunks = [c for c in all_chunks if c["page_number"] == 1]
    p2_chunks = [c for c in all_chunks if c["page_number"] == 2]

    assert len(p1_chunks) >= 1
    assert len(p2_chunks) >= 1

    # Page 1 chunk must NOT contain Page 2 text
    assert "Page 2" not in p1_chunks[0]["text"]
    assert "Page 1" not in p2_chunks[0]["text"]


def test_unique_chunk_ids():
    """Ensure all generated chunk IDs across a multi-page document are unique."""
    chunker = TextChunker(chunk_size=80, chunk_overlap=20)
    doc_data = {
        "doc_id": "doc_multi_page",
        "filename": "multi.pdf",
        "pages": [
            {"page_number": 1, "text": "Long text for page one. " * 5},
            {"page_number": 2, "text": "Long text for page two. " * 5},
        ],
    }

    chunks = chunker.chunk_document(doc_data)
    chunk_ids = [c["chunk_id"] for c in chunks]

    assert len(chunk_ids) == len(set(chunk_ids)), "All chunk IDs must be strictly unique!"
