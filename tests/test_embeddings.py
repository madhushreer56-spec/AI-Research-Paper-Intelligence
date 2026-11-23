"""
Unit & Integration Tests for Phase 4: Embedding Generation with Sentence Transformers.
Covers model caching, batch vectorization, dimension verification, normalization,
metadata preservation, and numerical safety.
"""

import numpy as np
import pytest
from src.embeddings import (
    EmbeddingService,
    EmbeddingError,
    InvalidInputError,
)


@pytest.fixture(scope="module")
def embedding_service():
    """Module-level fixture to instantiate EmbeddingService once across tests."""
    return EmbeddingService(model_name="all-MiniLM-L6-v2")


def test_model_loading_and_singleton_reuse(embedding_service):
    """Ensure the model is loaded properly and cached across calls/instances."""
    model_1 = embedding_service.load_model()
    assert model_1 is not None

    # Instantiate a second service with the same model name
    service_2 = EmbeddingService(model_name="all-MiniLM-L6-v2")
    model_2 = service_2.load_model()

    # Must be the exact same cached object in memory
    assert model_1 is model_2


def test_embedding_dimensions(embedding_service):
    """Ensure all-MiniLM-L6-v2 produces exactly 384 dimensions."""
    assert embedding_service.dimension == 384


def test_single_text_embedding_generation(embedding_service):
    """Test generating an embedding for a single text string."""
    text = "The self-attention mechanism computes pairwise token representations."
    embeddings = embedding_service.generate_embeddings([text])

    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (1, 384)
    assert embeddings.dtype == np.float32


def test_multiple_text_embeddings_count(embedding_service):
    """Test generating embeddings for a batch of multiple passages."""
    passages = [
        "Passage 1: Introduction to neural language modeling.",
        "Passage 2: Recurrent neural networks suffer from vanishing gradients.",
        "Passage 3: Transformers solve vanishing gradients with residual connections.",
    ]
    embeddings = embedding_service.generate_embeddings(passages, batch_size=2)

    assert embeddings.shape == (3, 384)


def test_empty_input_handling(embedding_service):
    """Ensure empty list returns an empty array with shape (0, 384)."""
    embeddings = embedding_service.generate_embeddings([])

    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (0, 384)


def test_finite_numerical_values(embedding_service):
    """Ensure embeddings contain valid finite numbers without NaN or Inf."""
    texts = ["Sample academic hypothesis and mathematical evaluation."]
    embeddings = embedding_service.generate_embeddings(texts)

    assert np.isfinite(embeddings).all()
    assert not np.isnan(embeddings).any()


def test_normalized_embeddings_unit_length(embedding_service):
    """Ensure normalized embeddings have an L2 norm of 1.0 (unit vectors)."""
    texts = [
        "First research passage on gradient descent.",
        "Second research passage on stochastic optimization.",
    ]
    embeddings = embedding_service.generate_embeddings(texts, normalize=True)

    norms = np.linalg.norm(embeddings, axis=1)
    for norm in norms:
        assert pytest.approx(norm, abs=1e-5) == 1.0


def test_embed_query(embedding_service):
    """Test embed_query generates a 1D list of 384 floats for search queries."""
    query = "What optimizer was used in the training setup?"
    query_vector = embedding_service.embed_query(query)

    assert isinstance(query_vector, list)
    assert len(query_vector) == 384
    assert all(isinstance(v, float) for v in query_vector)
    # Unit norm check
    norm = np.linalg.norm(query_vector)
    assert pytest.approx(norm, abs=1e-5) == 1.0


def test_embed_query_empty_input_error(embedding_service):
    """Ensure empty query raises InvalidInputError."""
    with pytest.raises(InvalidInputError, match="cannot be empty"):
        embedding_service.embed_query("")
    with pytest.raises(InvalidInputError, match="cannot be empty"):
        embedding_service.embed_query("   ")


def test_batch_processing(embedding_service):
    """Verify that batch processing works identically across different batch sizes."""
    texts = [f"Academic sentence number {i} discussing machine learning." for i in range(10)]

    emb_batch_2 = embedding_service.generate_embeddings(texts, batch_size=2)
    emb_batch_5 = embedding_service.generate_embeddings(texts, batch_size=5)

    assert emb_batch_2.shape == (10, 384)
    assert emb_batch_5.shape == (10, 384)
    # Embeddings must be identical regardless of batch size
    np.testing.assert_allclose(emb_batch_2, emb_batch_5, rtol=1e-5, atol=1e-5)


def test_metadata_preservation_in_chunks(embedding_service):
    """
    Ensure embed_chunks enriches chunk dictionaries with 'embedding' and
    'embedding_dim' while preserving 100% of the Phase 3 metadata.
    """
    raw_chunks = [
        {
            "chunk_id": "doc_test_p1_c1",
            "document_id": "doc_test",
            "paper_title": "attention.pdf",
            "page_number": 1,
            "chunk_index": 1,
            "text": "The transformer architecture replaces recurrent layers with multi-head self-attention.",
            "character_count": 88,
        },
        {
            "chunk_id": "doc_test_p1_c2",
            "document_id": "doc_test",
            "paper_title": "attention.pdf",
            "page_number": 1,
            "chunk_index": 2,
            "text": "Experiments show high BLEU scores on translation tasks.",
            "character_count": 55,
        },
    ]

    enriched = embedding_service.embed_chunks(raw_chunks, batch_size=2)

    assert len(enriched) == 2
    for idx, c in enumerate(enriched):
        # Verify original keys are intact
        assert c["chunk_id"] == raw_chunks[idx]["chunk_id"]
        assert c["document_id"] == raw_chunks[idx]["document_id"]
        assert c["paper_title"] == raw_chunks[idx]["paper_title"]
        assert c["page_number"] == raw_chunks[idx]["page_number"]
        assert c["chunk_index"] == raw_chunks[idx]["chunk_index"]
        assert c["text"] == raw_chunks[idx]["text"]
        assert c["character_count"] == raw_chunks[idx]["character_count"]

        # Verify new embedding fields
        assert "embedding" in c
        assert isinstance(c["embedding"], list)
        assert len(c["embedding"]) == 384
        assert c["embedding_dim"] == 384


def test_embed_chunks_empty_list(embedding_service):
    """Ensure embed_chunks gracefully handles empty chunk lists."""
    assert embedding_service.embed_chunks([]) == []
