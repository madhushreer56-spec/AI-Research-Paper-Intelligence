"""
Unit Tests for Phase 5: ChromaDB Integration and Vector Store Operations.
Tests persistence, collection management, metadata preservation, search,
deletion isolation, and error handling.
"""

import pytest
import numpy as np
from pathlib import Path

from src.vector_store import (
    VectorStore,
    InvalidChunkDataError,
    VectorStoreError,
    initialize_vector_store,
)


# -----------------------------------------------------------------------------
# Fixtures & Helpers
# -----------------------------------------------------------------------------
def make_dummy_embedding(seed: int = 42, dim: int = 384) -> list[float]:
    """Generate a reproducible, unit-normalized dummy embedding vector."""
    rng = np.random.RandomState(seed)
    vec = rng.randn(dim).astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec.tolist()


def create_sample_chunk(
    chunk_id: str,
    doc_id: str = "doc_1",
    paper_title: str = "Attention.pdf",
    page: int = 1,
    index: int = 1,
    text: str = "Sample chunk text for testing.",
    seed: int = 42,
) -> dict:
    """Helper to generate a valid chunk dictionary with embedding and metadata."""
    return {
        "chunk_id": chunk_id,
        "document_id": doc_id,
        "paper_title": paper_title,
        "page_number": page,
        "chunk_index": index,
        "text": text,
        "character_count": len(text),
        "embedding": make_dummy_embedding(seed=seed),
    }


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------
def test_vector_store_initialization(tmp_path):
    """Test ChromaDB persistent client initialization."""
    store = VectorStore(persist_directory=tmp_path, collection_name="test_papers")
    assert store.collection is not None
    assert store.collection.name == "test_papers"
    assert store.collection.count() == 0


def test_add_single_chunk(tmp_path):
    """Test adding one chunk to the vector store."""
    store = VectorStore(persist_directory=tmp_path)
    chunk = create_sample_chunk("chunk_1", doc_id="doc_a")

    count = store.add_chunks([chunk])
    assert count == 1
    assert store.collection.count() == 1


def test_add_multiple_chunks(tmp_path):
    """Test adding multiple chunks in batch."""
    store = VectorStore(persist_directory=tmp_path)
    chunks = [
        create_sample_chunk(f"c_{i}", doc_id="doc_a", index=i, seed=i)
        for i in range(1, 6)
    ]

    count = store.add_chunks(chunks)
    assert count == 5
    assert store.collection.count() == 5


def test_metadata_preservation(tmp_path):
    """Ensure all required metadata fields are stored and retrieved accurately."""
    store = VectorStore(persist_directory=tmp_path)
    chunk = create_sample_chunk(
        chunk_id="chunk_meta_test",
        doc_id="doc_deep_learning",
        paper_title="Deep Learning.pdf",
        page=4,
        index=2,
        text="Backpropagation computes gradients using the chain rule.",
    )

    store.add_chunks([chunk])
    records = store.collection.get(ids=["chunk_meta_test"], include=["metadatas", "documents"])

    assert len(records["ids"]) == 1
    meta = records["metadatas"][0]
    assert meta["document_id"] == "doc_deep_learning"
    assert meta["paper_title"] == "Deep Learning.pdf"
    assert meta["page_number"] == 4
    assert meta["chunk_index"] == 2
    assert meta["character_count"] == len(chunk["text"])
    assert records["documents"][0] == chunk["text"]


def test_duplicate_chunk_id_handling_upsert(tmp_path):
    """
    Ensure adding a chunk with an existing ID updates the record without creating duplicates.
    """
    store = VectorStore(persist_directory=tmp_path)
    chunk_v1 = create_sample_chunk("c_dup", text="Version 1 text")
    chunk_v2 = create_sample_chunk("c_dup", text="Version 2 updated text")

    store.add_chunks([chunk_v1])
    assert store.collection.count() == 1

    # Add chunk with identical chunk_id
    store.add_chunks([chunk_v2])
    assert store.collection.count() == 1  # Count must remain 1

    records = store.collection.get(ids=["c_dup"], include=["documents"])
    assert records["documents"][0] == "Version 2 updated text"


def test_invalid_embedding_dimension(tmp_path):
    """Ensure vectors with incorrect dimensions are rejected with InvalidChunkDataError."""
    store = VectorStore(persist_directory=tmp_path)
    bad_chunk = create_sample_chunk("c_bad_dim")
    bad_chunk["embedding"] = [0.1] * 128  # 128 instead of 384

    with pytest.raises(InvalidChunkDataError, match="invalid embedding dimension"):
        store.add_chunks([bad_chunk])


def test_empty_chunk_list_handling(tmp_path):
    """Ensure empty chunk list returns 0 without raising exceptions."""
    store = VectorStore(persist_directory=tmp_path)
    assert store.add_chunks([]) == 0
    assert store.collection.count() == 0


def test_search_similar_chunks(tmp_path):
    """Ensure semantic search returns ranked chunks with similarity scores."""
    store = VectorStore(persist_directory=tmp_path)

    # Use distinct known vectors
    vec_target = make_dummy_embedding(seed=10)
    vec_other = make_dummy_embedding(seed=99)

    chunk_target = create_sample_chunk("c_target", text="Target research content", seed=10)
    chunk_other = create_sample_chunk("c_other", text="Unrelated topic content", seed=99)

    store.add_chunks([chunk_target, chunk_other])

    # Search using the target vector
    results = store.search_similar_chunks(query_embedding=vec_target, top_k=2)

    assert len(results) == 2
    # The first result must be the exact target chunk with high similarity
    assert results[0]["chunk_id"] == "c_target"
    assert results[0]["similarity_score"] > 0.99
    assert results[0]["text"] == "Target research content"
    assert "metadata" in results[0]


def test_search_with_document_filter(tmp_path):
    """Ensure document_id filter restricts search to the specified paper."""
    store = VectorStore(persist_directory=tmp_path)
    query_vec = make_dummy_embedding(seed=5)

    c1 = create_sample_chunk("c_doc1", doc_id="doc_1", seed=5)
    c2 = create_sample_chunk("c_doc2", doc_id="doc_2", seed=5)
    store.add_chunks([c1, c2])

    results = store.search_similar_chunks(query_embedding=query_vec, top_k=5, document_id="doc_2")

    assert len(results) == 1
    assert results[0]["chunk_id"] == "c_doc2"
    assert results[0]["metadata"]["document_id"] == "doc_2"


def test_collection_statistics(tmp_path):
    """Test get_collection_stats retrieves accurate counts and document breakdowns."""
    store = VectorStore(persist_directory=tmp_path)
    assert store.get_collection_stats()["total_chunks"] == 0

    chunks = [
        create_sample_chunk("c1", doc_id="paper_A", paper_title="Paper A.pdf"),
        create_sample_chunk("c2", doc_id="paper_A", paper_title="Paper A.pdf"),
        create_sample_chunk("c3", doc_id="paper_B", paper_title="Paper B.pdf"),
    ]
    store.add_chunks(chunks)

    stats = store.get_collection_stats()
    assert stats["total_chunks"] == 3
    assert stats["total_documents"] == 2

    doc_ids = {d["document_id"] for d in stats["documents"]}
    assert doc_ids == {"paper_A", "paper_B"}


def test_delete_document_and_isolation(tmp_path):
    """
    Ensure deleting a document removes all its chunks while leaving unrelated papers untouched.
    """
    store = VectorStore(persist_directory=tmp_path)
    chunks = [
        create_sample_chunk("c1_a", doc_id="paper_A"),
        create_sample_chunk("c2_a", doc_id="paper_A"),
        create_sample_chunk("c1_b", doc_id="paper_B"),
    ]
    store.add_chunks(chunks)
    assert store.collection.count() == 3

    # Delete Paper A
    deleted = store.delete_document("paper_A")
    assert deleted == 2
    assert store.collection.count() == 1

    # Verify Paper B chunks remain
    remaining = store.collection.get()
    assert remaining["ids"] == ["c1_b"]


def test_database_persistence_across_reopen(tmp_path):
    """
    Verify that data written to disk remains accessible when a new VectorStore
    instance connects to the same directory path.
    """
    # 1. Initialize and add data
    store1 = VectorStore(persist_directory=tmp_path, collection_name="persistent_test")
    chunk = create_sample_chunk("persisted_chunk_1", text="Persistent empirical proof.")
    store1.add_chunks([chunk])
    assert store1.collection.count() == 1
    del store1

    # 2. Re-open connection to the same directory
    store2 = VectorStore(persist_directory=tmp_path, collection_name="persistent_test")
    assert store2.collection.count() == 1

    records = store2.collection.get(ids=["persisted_chunk_1"], include=["documents"])
    assert len(records["ids"]) == 1
    assert records["documents"][0] == "Persistent empirical proof."


def test_clear_collection(tmp_path):
    """Test clearing all records from the collection."""
    store = VectorStore(persist_directory=tmp_path)
    store.add_chunks([create_sample_chunk("c1"), create_sample_chunk("c2")])
    assert store.collection.count() == 2

    store.clear_collection()
    assert store.collection.count() == 0
