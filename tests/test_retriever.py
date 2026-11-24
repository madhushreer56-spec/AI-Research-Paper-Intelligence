"""
Unit Tests for Phase 6: Semantic Context Retriever.
Tests query vectorization, ChromaDB retrieval, result ranking, thresholding,
document filtering, error handling, and component failures.
"""

import pytest
import numpy as np
from unittest.mock import MagicMock

from src.retriever import Retriever, InvalidQueryError, RetrievalError
from src.vector_store import VectorStore
from src.embeddings import EmbeddingService


# -----------------------------------------------------------------------------
# Fixtures & Mock Utilities
# -----------------------------------------------------------------------------
def make_mock_embedding(dim: int = 384) -> list[float]:
    """Generate a valid 384-dimensional unit vector."""
    vec = [0.1] * dim
    norm = np.linalg.norm(vec)
    return (np.array(vec) / norm).tolist()


@pytest.fixture
def mock_embedding_service():
    """Mock EmbeddingService that avoids downloading or running model weights."""
    service = MagicMock(spec=EmbeddingService)
    service.embed_query.return_value = make_mock_embedding()
    service.dimension = 384
    return service


@pytest.fixture
def mock_vector_store():
    """Mock VectorStore returning controlled search results."""
    store = MagicMock(spec=VectorStore)
    store.count.return_value = 5
    store.search_similar_chunks.return_value = [
        {
            "chunk_id": "chunk_1",
            "text": "Self-attention mechanism computes pairwise affinities.",
            "distance": 0.12,
            "similarity_score": 0.88,
            "metadata": {
                "document_id": "doc_attention",
                "paper_title": "Attention Is All You Need",
                "page_number": 2,
                "chunk_index": 1,
                "character_count": 55,
            },
        },
        {
            "chunk_id": "chunk_2",
            "text": "Transformers eliminate recurrence using position encodings.",
            "distance": 0.25,
            "similarity_score": 0.75,
            "metadata": {
                "document_id": "doc_attention",
                "paper_title": "Attention Is All You Need",
                "page_number": 3,
                "chunk_index": 2,
                "character_count": 59,
            },
        },
    ]
    return store


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------
def test_retriever_initialization():
    """Test Retriever instance creation with injected mocks."""
    mock_store = MagicMock(spec=VectorStore)
    mock_emb = MagicMock(spec=EmbeddingService)
    retriever = Retriever(vector_store=mock_store, embedding_service=mock_emb)

    assert retriever.vector_store is mock_store
    assert retriever.embedding_service is mock_emb


def test_query_embedding_generation(mock_vector_store, mock_embedding_service):
    """Ensure embed_query is called with the user query string."""
    retriever = Retriever(
        vector_store=mock_vector_store,
        embedding_service=mock_embedding_service,
    )

    retriever.retrieve("What is self-attention?", top_k=2)
    mock_embedding_service.embed_query.assert_called_once_with("What is self-attention?")


def test_successful_retrieval_and_metadata(mock_vector_store, mock_embedding_service):
    """Ensure retrieved items contain all required metadata and content fields."""
    retriever = Retriever(
        vector_store=mock_vector_store,
        embedding_service=mock_embedding_service,
    )

    results = retriever.retrieve("Transformer architecture", top_k=2)

    assert len(results) == 2
    first = results[0]
    assert first["chunk_id"] == "chunk_1"
    assert first["document_id"] == "doc_attention"
    assert first["paper_title"] == "Attention Is All You Need"
    assert first["page_number"] == 2
    assert first["chunk_index"] == 1
    assert "Self-attention" in first["text"]
    assert first["similarity_score"] == 0.88


def test_correct_result_ranking_descending(mock_vector_store, mock_embedding_service):
    """Verify that results are strictly sorted from most relevant to least relevant."""
    mock_vector_store.search_similar_chunks.return_value = [
        {"chunk_id": "c_low", "text": "Low match", "similarity_score": 0.40, "distance": 0.60, "metadata": {"page_number": 1}},
        {"chunk_id": "c_high", "text": "High match", "similarity_score": 0.95, "distance": 0.05, "metadata": {"page_number": 1}},
        {"chunk_id": "c_mid", "text": "Mid match", "similarity_score": 0.70, "distance": 0.30, "metadata": {"page_number": 1}},
    ]

    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)
    results = retriever.retrieve("Query", top_k=3)

    scores = [r["similarity_score"] for r in results]
    assert scores == [0.95, 0.70, 0.40]


def test_top_k_clamping(mock_vector_store, mock_embedding_service):
    """Ensure top_k is clamped to MAX_TOP_K (10)."""
    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)

    retriever.retrieve("Query", top_k=50)
    # search_similar_chunks should receive clamped top_k = 10
    _, kwargs = mock_vector_store.search_similar_chunks.call_args
    assert kwargs["top_k"] == 10


def test_document_specific_filtering(mock_vector_store, mock_embedding_service):
    """Ensure document_id filter is passed to the underlying vector store."""
    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)

    retriever.retrieve("Query", top_k=3, document_id="doc_rag_paper")
    _, kwargs = mock_vector_store.search_similar_chunks.call_args
    assert kwargs["document_id"] == "doc_rag_paper"


def test_empty_query_raises_invalid_query_error(mock_vector_store, mock_embedding_service):
    """Ensure empty or whitespace queries raise InvalidQueryError."""
    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)

    with pytest.raises(InvalidQueryError, match="non-empty string"):
        retriever.retrieve("")

    with pytest.raises(InvalidQueryError, match="non-empty string"):
        retriever.retrieve("    \t\n  ")


def test_invalid_top_k_raises_value_error(mock_vector_store, mock_embedding_service):
    """Ensure top_k <= 0 raises ValueError."""
    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)

    with pytest.raises(ValueError, match="top_k must be an integer >= 1"):
        retriever.retrieve("Query", top_k=0)

    with pytest.raises(ValueError, match="top_k must be an integer >= 1"):
        retriever.retrieve("Query", top_k=-5)


def test_empty_database_returns_empty_list(mock_vector_store, mock_embedding_service):
    """Ensure searching an empty vector store returns [] without invoking embedding."""
    mock_vector_store.count.return_value = 0
    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)

    results = retriever.retrieve("Any query", top_k=5)
    assert results == []
    # embed_query should not even be called when DB is empty
    mock_embedding_service.embed_query.assert_not_called()


def test_similarity_threshold_filtering(mock_vector_store, mock_embedding_service):
    """Ensure chunks below min_similarity are filtered out."""
    mock_vector_store.search_similar_chunks.return_value = [
        {"chunk_id": "c1", "similarity_score": 0.85, "distance": 0.15, "text": "High", "metadata": {}},
        {"chunk_id": "c2", "similarity_score": 0.65, "distance": 0.35, "text": "Medium", "metadata": {}},
        {"chunk_id": "c3", "similarity_score": 0.40, "distance": 0.60, "text": "Low", "metadata": {}},
    ]

    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)
    results = retriever.retrieve("Query", min_similarity=0.70)

    assert len(results) == 1
    assert results[0]["chunk_id"] == "c1"


def test_invalid_similarity_threshold_raises_value_error(mock_vector_store, mock_embedding_service):
    """Ensure min_similarity outside [0.0, 1.0] raises ValueError."""
    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)

    with pytest.raises(ValueError, match="min_similarity must be between 0.0 and 1.0"):
        retriever.retrieve("Query", min_similarity=1.5)

    with pytest.raises(ValueError, match="min_similarity must be between 0.0 and 1.0"):
        retriever.retrieve("Query", min_similarity=-0.2)


def test_embedding_failure_handling(mock_vector_store, mock_embedding_service):
    """Ensure embedding model exceptions are captured and raised as RetrievalError."""
    mock_embedding_service.embed_query.side_effect = Exception("Model out of memory")
    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)

    with pytest.raises(RetrievalError, match="Failed to generate query embedding"):
        retriever.retrieve("Query")


def test_database_search_failure_handling(mock_vector_store, mock_embedding_service):
    """Ensure database query exceptions are raised as RetrievalError."""
    mock_vector_store.search_similar_chunks.side_effect = Exception("Disk I/O error")
    retriever = Retriever(vector_store=mock_vector_store, embedding_service=mock_embedding_service)

    with pytest.raises(RetrievalError, match="Vector database search failed"):
        retriever.retrieve("Query")
