"""
Unit Tests for Phase 8: Structured Research Paper Summarization Engine.
Tests all 8 canonical dimensions, overall summary generation, comprehensive mode,
per-dimension mode, missing information handling, citation extraction, and error propagation.
"""

import pytest
from unittest.mock import MagicMock

from src.summarizer import (
    PaperSummarizer,
    CANONICAL_DIMENSIONS,
    DIMENSION_TITLES,
    SummarizationError,
    PaperNotFoundError,
    DimensionNotFoundError,
    SUMMARIZER_SYSTEM_PROMPT,
)
from src.retriever import Retriever, RetrievalError
from src.llm_service import LLMService, LLMError, APIKeyMissingError


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------
@pytest.fixture
def sample_paper_chunks():
    """Sample chunks from a paper discussing Attention Is All You Need."""
    return [
        {
            "chunk_id": "doc_attn_p1_c1",
            "document_id": "doc_attention",
            "paper_title": "Attention Is All You Need",
            "page_number": 1,
            "chunk_index": 1,
            "text": "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks. We propose the Transformer, based solely on attention mechanisms.",
            "character_count": 182,
            "distance": 0.12,
            "similarity_score": 0.88,
        },
        {
            "chunk_id": "doc_attn_p3_c1",
            "document_id": "doc_attention",
            "paper_title": "Attention Is All You Need",
            "page_number": 3,
            "chunk_index": 1,
            "text": "An attention function maps a query and a set of key-value pairs to an output. Scaled Dot-Product Attention computes softmax(QK^T / sqrt(d_k))V.",
            "character_count": 145,
            "distance": 0.15,
            "similarity_score": 0.85,
        },
        {
            "chunk_id": "doc_attn_p7_c1",
            "document_id": "doc_attention",
            "paper_title": "Attention Is All You Need",
            "page_number": 7,
            "chunk_index": 1,
            "text": "On the WMT 2014 English-to-German translation task, the big transformer model achieves 28.4 BLEU, improving over the existing best results.",
            "character_count": 140,
            "distance": 0.18,
            "similarity_score": 0.82,
        },
        {
            "chunk_id": "doc_attn_p10_c1",
            "document_id": "doc_attention",
            "paper_title": "Attention Is All You Need",
            "page_number": 10,
            "chunk_index": 1,
            "text": "We plan to extend the Transformer to problems involving input and output modalities other than text, such as images, audio and video.",
            "character_count": 135,
            "distance": 0.20,
            "similarity_score": 0.80,
        },
    ]


@pytest.fixture
def mock_retriever(sample_paper_chunks):
    """Mock Retriever returning sample paper chunks."""
    retriever = MagicMock(spec=Retriever)
    retriever.retrieve.return_value = sample_paper_chunks
    mock_store = MagicMock()
    mock_store.get_collection_stats.return_value = {
        "documents": [
            {"document_id": "doc_attention", "paper_title": "Attention Is All You Need", "chunk_count": 4}
        ]
    }
    retriever.vector_store = mock_store
    return retriever


@pytest.fixture
def mock_llm_service():
    """Mock LLMService generating mock academic responses."""
    llm = MagicMock(spec=LLMService)
    llm.provider = "groq"
    llm.model = "llama-3.3-70b-versatile"
    llm.generate.return_value = (
        "### Overall Summary\n"
        "The authors propose the Transformer architecture [Attention Is All You Need, Page 1], "
        "eschewing recurrence in favor of self-attention.\n\n"
        "### Structured Dimensions\n"
        "#### Research Problem and Objective\n"
        "Overcoming sequential computation bottlenecks of RNNs [Attention Is All You Need, Page 1].\n\n"
        "#### Proposed Methodology\n"
        "A novel sequence-to-sequence model utilizing stacked self-attention [Attention Is All You Need, Page 1].\n\n"
        "#### Models and Algorithms\n"
        "Scaled Dot-Product and Multi-Head Attention mechanisms [Attention Is All You Need, Page 3].\n\n"
        "#### Dataset Description\n"
        "Evaluated on WMT 2014 English-to-German and English-to-French benchmarks [Attention Is All You Need, Page 7].\n\n"
        "#### Experimental Setup and Results\n"
        "Achieved 28.4 BLEU on English-to-German translation [Attention Is All You Need, Page 7].\n\n"
        "#### Key Findings and Contributions\n"
        "First transduction model relying entirely on self-attention [Attention Is All You Need, Page 1].\n\n"
        "#### Limitations\n"
        "Quadratic memory complexity with respect to sequence length [Attention Is All You Need, Page 3].\n\n"
        "#### Future Scope\n"
        "Extending the model to image, audio, and video modalities [Attention Is All You Need, Page 10]."
    )
    return llm


# -----------------------------------------------------------------------------
# 1. Canonical Dimension Definition Tests
# -----------------------------------------------------------------------------
def test_canonical_dimensions_structure():
    """Verify that exactly 8 canonical dimensions are configured with title, query, and focus."""
    assert len(CANONICAL_DIMENSIONS) == 8
    expected_titles = [
        "Research Problem and Objective",
        "Proposed Methodology",
        "Models and Algorithms",
        "Dataset Description",
        "Experimental Setup and Results",
        "Key Findings and Contributions",
        "Limitations",
        "Future Scope",
    ]
    for key, cfg in CANONICAL_DIMENSIONS.items():
        assert "title" in cfg
        assert "query" in cfg
        assert "focus" in cfg
        assert cfg["title"] in expected_titles

    assert len(DIMENSION_TITLES) == 8


# -----------------------------------------------------------------------------
# 2. Summarizer Initialization & Telemetry Tests
# -----------------------------------------------------------------------------
def test_summarizer_initialization(mock_retriever, mock_llm_service):
    """Ensure PaperSummarizer initializes properly with injected components."""
    summarizer = PaperSummarizer(
        retriever=mock_retriever,
        llm_service=mock_llm_service,
        system_prompt=SUMMARIZER_SYSTEM_PROMPT,
    )
    assert summarizer.retriever is mock_retriever
    assert summarizer.llm_service is mock_llm_service
    assert summarizer.system_prompt == SUMMARIZER_SYSTEM_PROMPT


def test_resolve_paper_title(mock_retriever, mock_llm_service):
    """Ensure paper title is correctly looked up from vector store statistics."""
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)
    title = summarizer._resolve_paper_title("doc_attention")
    assert title == "Attention Is All You Need"


# -----------------------------------------------------------------------------
# 3. Individual Dimension Summarization Tests
# -----------------------------------------------------------------------------
def test_summarize_dimension_success(mock_retriever, mock_llm_service):
    """Ensure single dimension summarization queries retriever and calls LLM."""
    mock_llm_service.generate.return_value = (
        "Scaled Dot-Product attention computes attention weights [Attention Is All You Need, Page 3]."
    )
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    res = summarizer.summarize_dimension(
        document_id="doc_attention",
        dimension_key="models_algorithms",
        top_k=3,
        paper_title="Attention Is All You Need",
    )

    mock_retriever.retrieve.assert_called_once()
    mock_llm_service.generate.assert_called_once()

    assert res["dimension"] == "Models and Algorithms"
    assert "Scaled Dot-Product attention" in res["summary"]
    assert res["has_context"] is True
    assert len(res["citations"]) > 0


def test_summarize_dimension_by_full_title(mock_retriever, mock_llm_service):
    """Ensure dimension can be looked up by full human title."""
    mock_llm_service.generate.return_value = "Methodology summary."
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    res = summarizer.summarize_dimension(
        document_id="doc_attention",
        dimension_key="Proposed Methodology",
    )
    assert res["dimension"] == "Proposed Methodology"


def test_summarize_dimension_invalid_dimension_error(mock_retriever, mock_llm_service):
    """Ensure unrecognized dimension raises DimensionNotFoundError."""
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(DimensionNotFoundError, match="is not recognized"):
        summarizer.summarize_dimension(
            document_id="doc_attention",
            dimension_key="unknown_dimension_name",
        )


def test_summarize_dimension_empty_doc_id_error(mock_retriever, mock_llm_service):
    """Ensure empty document_id raises PaperNotFoundError."""
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(PaperNotFoundError, match="Document ID cannot be empty"):
        summarizer.summarize_dimension(document_id="", dimension_key="models_algorithms")


def test_summarize_dimension_missing_information_handling(mock_retriever, mock_llm_service):
    """Ensure when retriever returns no chunks, LLM is not called and explicit message is returned."""
    mock_retriever.retrieve.return_value = []
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    res = summarizer.summarize_dimension(
        document_id="doc_attention",
        dimension_key="limitations",
    )

    mock_llm_service.generate.assert_not_called()
    assert res["has_context"] is False
    assert "Not explicitly stated in the retrieved passages" in res["summary"]
    assert res["citations"] == []


# -----------------------------------------------------------------------------
# 4. Overall Summary Generation Tests
# -----------------------------------------------------------------------------
def test_generate_overall_summary_success(mock_retriever, mock_llm_service):
    """Ensure generate_overall_summary retrieves broad context and generates executive summary."""
    mock_llm_service.generate.return_value = (
        "The paper introduces the Transformer, a novel neural architecture [Attention Is All You Need, Page 1]."
    )
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    res = summarizer.generate_overall_summary(
        document_id="doc_attention",
        top_k=5,
        paper_title="Attention Is All You Need",
    )

    assert "Transformer, a novel neural architecture" in res["overall_summary"]
    assert res["has_context"] is True
    assert len(res["citations"]) > 0


def test_generate_overall_summary_empty_doc(mock_retriever, mock_llm_service):
    """Ensure empty retrieval returns fallback without invoking LLM."""
    mock_retriever.retrieve.return_value = []
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    res = summarizer.generate_overall_summary(document_id="doc_empty")

    mock_llm_service.generate.assert_not_called()
    assert res["has_context"] is False
    assert "No supporting context passages found" in res["overall_summary"]


# -----------------------------------------------------------------------------
# 5. Full 8-Dimension Paper Summarization Tests
# -----------------------------------------------------------------------------
def test_summarize_paper_comprehensive_mode(mock_retriever, mock_llm_service):
    """Ensure comprehensive mode returns overall summary and all 8 parsed dimensions."""
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    result = summarizer.summarize_paper(
        document_id="doc_attention",
        paper_title="Attention Is All You Need",
        mode="comprehensive",
    )

    assert result["document_id"] == "doc_attention"
    assert result["paper_title"] == "Attention Is All You Need"
    assert "The authors propose the Transformer" in result["overall_summary"]
    assert len(result["dimensions"]) == 8

    # Verify all 8 dimensions are populated
    for title in DIMENSION_TITLES:
        assert title in result["dimensions"]
        assert "content" in result["dimensions"][title]
        assert len(result["dimensions"][title]["content"]) > 0

    assert len(result["citations"]) > 0
    assert result["has_context"] is True
    assert result["provider"] == "groq"


def test_summarize_paper_per_dimension_mode(mock_retriever, mock_llm_service):
    """Ensure per-dimension mode evaluates each dimension sequentially."""
    mock_llm_service.generate.return_value = "Detailed dimension content [Page 2]."
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    result = summarizer.summarize_paper(
        document_id="doc_attention",
        paper_title="Attention Is All You Need",
        mode="per_dimension",
    )

    assert len(result["dimensions"]) == 8
    assert result["overall_summary"] == "Detailed dimension content [Page 2]."


def test_summarize_paper_subset_dimensions(mock_retriever, mock_llm_service):
    """Ensure requesting a subset of dimensions only summarizes that subset."""
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    result = summarizer.summarize_paper(
        document_id="doc_attention",
        paper_title="Attention Is All You Need",
        dimensions=["Limitations", "Future Scope"],
        mode="comprehensive",
    )

    assert len(result["dimensions"]) == 2
    assert "Limitations" in result["dimensions"]
    assert "Future Scope" in result["dimensions"]


def test_summarize_paper_empty_database_handling(mock_retriever, mock_llm_service):
    """Ensure empty retrieval returns graceful missing data structure across dimensions."""
    mock_retriever.retrieve.return_value = []
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    result = summarizer.summarize_paper(
        document_id="doc_nonexistent",
        mode="comprehensive",
    )

    assert result["has_context"] is False
    assert "No supporting context passages found" in result["overall_summary"]
    assert len(result["dimensions"]) == 8
    for dim in result["dimensions"].values():
        assert "Not explicitly stated" in dim["content"]


# -----------------------------------------------------------------------------
# 6. Error Propagation Tests
# -----------------------------------------------------------------------------
def test_summarizer_api_key_missing_error(mock_retriever, mock_llm_service):
    """Ensure APIKeyMissingError bubbles up cleanly from LLM service."""
    mock_llm_service.generate.side_effect = APIKeyMissingError("API key not configured")
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(APIKeyMissingError, match="API key not configured"):
        summarizer.summarize_dimension(document_id="doc_attention", dimension_key="methodology")


def test_summarizer_llm_error_propagation(mock_retriever, mock_llm_service):
    """Ensure LLMError bubbles up cleanly from LLM service."""
    mock_llm_service.generate.side_effect = LLMError("Rate limit exceeded")
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(LLMError, match="Rate limit exceeded"):
        summarizer.summarize_dimension(document_id="doc_attention", dimension_key="methodology")


def test_summarizer_retrieval_error_propagation(mock_retriever, mock_llm_service):
    """Ensure RetrievalError bubbles up cleanly from Retriever."""
    mock_retriever.retrieve.side_effect = RetrievalError("Vector search failure")
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(RetrievalError, match="Vector search failure"):
        summarizer.summarize_dimension(document_id="doc_attention", dimension_key="methodology")
