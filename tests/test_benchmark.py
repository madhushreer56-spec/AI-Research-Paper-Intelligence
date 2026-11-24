"""
Unit Tests for Phase 11: Performance Benchmarking and Evaluation Module.
Tests component execution latency profiling, IR retrieval metrics (Precision@K,
Recall@K, MRR), citation page bounds and title validation, error handling,
and benchmark report generation.
"""

import pytest
import pandas as pd
from unittest.mock import MagicMock, patch
from pathlib import Path

from src.benchmark import (
    PerformanceProfiler,
    RetrievalEvaluator,
    CitationEvaluator,
    BenchmarkError,
    EmptyBenchmarkDatasetError,
    InvalidEvaluationDataError,
    format_benchmark_dataframe,
    build_benchmark_markdown_report,
)
from src.retriever import Retriever
from src.llm_service import LLMService
from src.embeddings import EmbeddingService
from src.vector_store import VectorStore


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------
@pytest.fixture
def mock_retriever():
    """Mock Retriever returning controlled chunks."""
    retriever = MagicMock(spec=Retriever)
    retriever.retrieve.return_value = [
        {
            "chunk_id": "c1",
            "document_id": "doc_attention",
            "paper_title": "Attention Is All You Need",
            "page_number": 3,
            "text": "Scaled dot-product attention computes softmax weights.",
            "similarity_score": 0.88,
        },
        {
            "chunk_id": "c2",
            "document_id": "doc_bert",
            "paper_title": "BERT: Pre-training",
            "page_number": 2,
            "text": "Bidirectional representations with masked language models.",
            "similarity_score": 0.75,
        },
    ]
    return retriever


@pytest.fixture
def mock_llm_service():
    """Mock LLMService returning grounded text."""
    llm = MagicMock(spec=LLMService)
    llm.provider = "groq"
    llm.model = "llama-3.3-70b-versatile"
    llm.generate.return_value = "The Transformer relies on scaled dot-product attention [Attention Is All You Need, Page 3]."
    return llm


@pytest.fixture
def mock_embedding_service():
    """Mock EmbeddingService returning 384-d numpy array."""
    emb = MagicMock(spec=EmbeddingService)
    emb.generate_embeddings.return_value = MagicMock(shape=(2, 384))
    return emb


@pytest.fixture
def mock_vector_store():
    """Mock VectorStore returning insertion count."""
    vs = MagicMock(spec=VectorStore)
    vs.add_chunks.return_value = 2
    return vs


# -----------------------------------------------------------------------------
# 1. Performance Profiler Tests
# -----------------------------------------------------------------------------
def test_profile_pdf_extraction_nonexistent_file():
    """Ensure profiling a non-existent PDF returns FAILED status and error."""
    profiler = PerformanceProfiler()
    res = profiler.profile_pdf_extraction("non_existent_file_xyz.pdf")

    assert res["stage"] == "PDF Extraction"
    assert res["status"] == "FAILED"
    assert "File not found" in res["error"]
    assert res["output_pages"] == 0


def test_profile_text_chunking_empty_input():
    """Ensure chunking profile handles empty pages list gracefully."""
    profiler = PerformanceProfiler()
    res = profiler.profile_text_chunking(pages=[])

    assert res["status"] == "FAILED"
    assert "No input pages" in res["error"]


def test_profile_text_chunking_success():
    """Ensure chunking profile records execution time and output chunk count."""
    profiler = PerformanceProfiler()
    pages = [
        {
            "document_id": "doc_test",
            "paper_title": "test.pdf",
            "page_number": 1,
            "text": "This is a scientific paper abstract evaluating neural networks across multiple domains.",
        }
    ]
    res = profiler.profile_text_chunking(pages)

    assert res["status"] == "SUCCESS"
    assert res["execution_time_seconds"] >= 0.0
    assert res["output_chunks"] >= 1
    assert res["error"] is None


def test_profile_embedding_generation_empty():
    """Ensure embedding profile handles empty text list."""
    profiler = PerformanceProfiler()
    res = profiler.profile_embedding_generation(texts=[])

    assert res["status"] == "FAILED"
    assert "cannot be empty" in res["error"]


def test_profile_embedding_generation_success(mock_embedding_service):
    """Ensure embedding generation profile measures latency and dimensions."""
    profiler = PerformanceProfiler(embedding_service=mock_embedding_service)
    res = profiler.profile_embedding_generation(texts=["Text 1", "Text 2"])

    assert res["status"] == "SUCCESS"
    assert res["input_count"] == 2
    assert res["embedding_dimension"] == 384
    mock_embedding_service.generate_embeddings.assert_called_once()


def test_profile_chromadb_insertion(mock_vector_store):
    """Ensure vector store insertion profile records chunk count."""
    profiler = PerformanceProfiler(vector_store=mock_vector_store)
    res = profiler.profile_chromadb_insertion(chunks=[{"chunk_id": "c1"}, {"chunk_id": "c2"}])

    assert res["status"] == "SUCCESS"
    assert res["chunks_inserted"] == 2


def test_profile_semantic_retrieval(mock_retriever):
    """Ensure semantic retrieval profile measures latency and result count."""
    profiler = PerformanceProfiler(retriever=mock_retriever)
    res = profiler.profile_semantic_retrieval(query="attention mechanism", top_k=2)

    assert res["status"] == "SUCCESS"
    assert res["retrieved_count"] == 2
    assert res["execution_time_ms"] >= 0.0


def test_profile_rag_query(mock_retriever, mock_llm_service):
    """Ensure end-to-end RAG query profile measures response time."""
    profiler = PerformanceProfiler(retriever=mock_retriever, llm_service=mock_llm_service)
    res = profiler.profile_rag_query(query="What is attention?")

    assert res["status"] == "SUCCESS"
    assert res["has_context"] is True
    assert res["execution_time_seconds"] >= 0.0


# -----------------------------------------------------------------------------
# 2. Retrieval Evaluation (IR Metrics) Tests
# -----------------------------------------------------------------------------
def test_precision_at_k_calculation():
    """Verify Precision@K calculation against known manual ground truth."""
    retrieved = ["doc_a", "doc_b", "doc_c", "doc_d"]
    relevant = {"doc_a", "doc_c"}

    # At K=2: 1 relevant ("doc_a") out of 2 -> 1/2 = 0.5
    assert RetrievalEvaluator.precision_at_k(retrieved, relevant, k=2) == 0.5

    # At K=4: 2 relevant ("doc_a", "doc_c") out of 4 -> 2/4 = 0.5
    assert RetrievalEvaluator.precision_at_k(retrieved, relevant, k=4) == 0.5

    # No relevant in retrieved
    assert RetrievalEvaluator.precision_at_k(retrieved, {"doc_x"}, k=2) == 0.0

    # Invalid K
    with pytest.raises(ValueError, match="k must be positive"):
        RetrievalEvaluator.precision_at_k(retrieved, relevant, k=0)


def test_recall_at_k_calculation():
    """Verify Recall@K calculation against known manual ground truth."""
    retrieved = ["doc_a", "doc_b", "doc_c"]
    relevant = {"doc_a", "doc_d"}

    # At K=1: 1 relevant ("doc_a") out of 2 total relevant -> 1/2 = 0.5
    assert RetrievalEvaluator.recall_at_k(retrieved, relevant, k=1) == 0.5

    # Empty relevant set
    assert RetrievalEvaluator.recall_at_k(retrieved, set(), k=2) == 0.0


def test_reciprocal_rank_calculation():
    """Verify Reciprocal Rank (RR) calculation."""
    # First item is relevant -> rank 1 -> RR = 1.0
    assert RetrievalEvaluator.reciprocal_rank(["doc_a", "doc_b"], {"doc_a"}) == 1.0

    # Second item is relevant -> rank 2 -> RR = 0.5
    assert RetrievalEvaluator.reciprocal_rank(["doc_x", "doc_a"], {"doc_a"}) == 0.5

    # Third item is relevant -> rank 3 -> RR = 1/3 = 0.3333
    assert pytest.approx(RetrievalEvaluator.reciprocal_rank(["doc_x", "doc_y", "doc_a"], {"doc_a"}), abs=1e-4) == 0.3333

    # No relevant item found -> RR = 0.0
    assert RetrievalEvaluator.reciprocal_rank(["doc_x", "doc_y"], {"doc_a"}) == 0.0


def test_mean_reciprocal_rank_calculation():
    """Verify Mean Reciprocal Rank (MRR) across queries."""
    q_retrieved = [
        ["doc_a", "doc_b"],  # RR = 1.0
        ["doc_x", "doc_b"],  # RR = 0.5
        ["doc_x", "doc_y"],  # RR = 0.0
    ]
    q_relevant = [
        {"doc_a"},
        {"doc_b"},
        {"doc_z"},
    ]
    # Expected MRR = (1.0 + 0.5 + 0.0) / 3 = 0.5
    mrr = RetrievalEvaluator.mean_reciprocal_rank(q_retrieved, q_relevant)
    assert mrr == 0.5


def test_evaluate_retrieval_dataset_empty_error():
    """Ensure empty evaluation dataset raises EmptyBenchmarkDatasetError."""
    evaluator = RetrievalEvaluator()
    with pytest.raises(EmptyBenchmarkDatasetError, match="cannot be empty"):
        evaluator.evaluate_retrieval_dataset(dataset=[])


def test_evaluate_retrieval_dataset_success(mock_retriever):
    """Ensure evaluate_retrieval_dataset computes aggregate metrics and breakdown."""
    evaluator = RetrievalEvaluator()
    dataset = [
        {
            "query": "What is self-attention?",
            "relevant_document_ids": ["doc_attention"],
        },
        {
            "query": "How does BERT pre-train?",
            "relevant_document_ids": ["doc_bert"],
        },
    ]

    res = evaluator.evaluate_retrieval_dataset(dataset, retriever=mock_retriever, top_k=2)

    assert res["total_queries"] == 2
    assert "mean_precision@2" in res
    assert "mean_recall@2" in res
    assert "mean_reciprocal_rank" in res
    assert len(res["breakdown"]) == 2


# -----------------------------------------------------------------------------
# 3. Citation Validity & Integrity Tests
# -----------------------------------------------------------------------------
def test_validate_citation_valid():
    """Ensure citation with matching title and in-bounds page passes."""
    known = {
        "doc_attention": {"paper_title": "Attention Is All You Need", "total_pages": 15}
    }
    citation = {"paper_title": "Attention Is All You Need", "page_number": 4}

    audit = CitationEvaluator.validate_citation(citation, known)

    assert audit["title_valid"] is True
    assert audit["page_valid"] is True
    assert audit["out_of_bounds"] is False
    assert audit["status"] == "VALID"


def test_validate_citation_out_of_bounds_page():
    """Ensure citation with page exceeding document's total pages is flagged."""
    known = {
        "doc_attention": {"paper_title": "Attention Is All You Need", "total_pages": 12}
    }
    citation = {"paper_title": "Attention Is All You Need", "page_number": 45}  # Page 45 > 12

    audit = CitationEvaluator.validate_citation(citation, known)

    assert audit["title_valid"] is True
    assert audit["page_valid"] is False
    assert audit["out_of_bounds"] is True
    assert audit["status"] == "INVALID"


def test_validate_citation_unknown_title():
    """Ensure citation with invented / non-existent title is flagged."""
    known = {
        "doc_attention": {"paper_title": "Attention Is All You Need", "total_pages": 12}
    }
    citation = {"paper_title": "Fictional Hallucinated Paper", "page_number": 3}

    audit = CitationEvaluator.validate_citation(citation, known)

    assert audit["title_valid"] is False
    assert audit["status"] == "INVALID"


def test_evaluate_citations_batch():
    """Ensure batch citation evaluation computes valid rates and lexical overlap."""
    known = {
        "doc_attention": {"paper_title": "Attention Is All You Need", "total_pages": 10}
    }
    citations = [
        {"paper_title": "Attention Is All You Need", "page_number": 2},
        {"paper_title": "Attention Is All You Need", "page_number": 50},  # Invalid page
    ]
    answer = "The Transformer relies on scaled dot-product attention."
    chunks = [
        {"text": "The Transformer uses scaled dot-product attention without recurrence."}
    ]

    report = CitationEvaluator.evaluate_citations_batch(
        citations=citations,
        known_documents=known,
        answer_text=answer,
        retrieved_chunks=chunks,
    )

    assert report["total_citations"] == 2
    assert report["valid_title_rate"] == 1.0
    assert report["valid_page_rate"] == 0.5
    assert report["out_of_bounds_count"] == 1
    assert report["lexical_support_score"] > 0.0
    assert report["audit_verdict"] == "STRUCTURAL_DEFECT_DETECTED"


# -----------------------------------------------------------------------------
# 4. Formatter & Exporter Tests
# -----------------------------------------------------------------------------
def test_format_benchmark_dataframe():
    """Ensure latency results format into a valid DataFrame."""
    latency_results = [
        {"stage": "PDF Extraction", "status": "SUCCESS", "execution_time_ms": 120.5, "execution_time_seconds": 0.12},
        {"stage": "Embedding Generation", "status": "SUCCESS", "execution_time_ms": 34.2, "execution_time_seconds": 0.034},
    ]
    df = format_benchmark_dataframe(latency_results)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert "Component / Pipeline Stage" in df.columns
    assert "Latency (ms)" in df.columns


def test_build_benchmark_markdown_report():
    """Ensure markdown report constructs tables and sections properly."""
    df = pd.DataFrame([{"Component": "PDF", "Latency": 10}])
    retrieval_eval = {
        "total_queries": 2,
        "top_k": 5,
        "mean_precision@5": 0.8,
        "mean_recall@5": 0.75,
        "mean_reciprocal_rank": 0.9,
    }
    citation_eval = {
        "total_citations": 4,
        "valid_title_rate": 1.0,
        "valid_page_rate": 1.0,
        "out_of_bounds_count": 0,
        "lexical_support_score": 0.85,
        "audit_verdict": "AUTOMATICALLY_VALID",
        "evaluation_notice": "Notice text.",
    }

    report = build_benchmark_markdown_report(df, retrieval_eval, citation_eval)

    assert "# AI Research Paper Intelligence Platform" in report
    assert "**Mean Precision@5:** 80.00%" in report
    assert "**Mean Reciprocal Rank (MRR):** 0.9000" in report
    assert "**Valid Document Title Rate:** 100.0%" in report
