"""
Unit Tests for Phase 9: Multi-Paper Comparative Matrix Engine.
Tests comparative dimensions, input validation, side-by-side matrix construction,
common approaches, methodological differences, research gaps, Markdown export, and error propagation.
"""

import pytest
import pandas as pd
from unittest.mock import MagicMock

from src.comparator import (
    PaperComparator,
    COMPARATIVE_DIMENSIONS,
    DIMENSION_QUERIES,
    ComparisonError,
    InsufficientPapersError,
    PaperNotFoundError,
    COMPARATOR_SYSTEM_PROMPT,
)
from src.retriever import Retriever, RetrievalError
from src.llm_service import LLMService, LLMError, APIKeyMissingError


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------
@pytest.fixture
def mock_retriever():
    """Mock Retriever returning controlled chunks for two papers."""
    retriever = MagicMock(spec=Retriever)

    def fake_retrieve(query, top_k=2, document_id=None, min_similarity=None):
        if document_id == "doc_transformer":
            return [
                {
                    "chunk_id": "c_attn_1",
                    "document_id": "doc_transformer",
                    "paper_title": "Attention Is All You Need",
                    "page_number": 3,
                    "chunk_index": 1,
                    "text": "The Transformer uses scaled dot-product attention instead of recurrence.",
                    "character_count": 72,
                    "distance": 0.12,
                    "similarity_score": 0.88,
                }
            ]
        elif document_id == "doc_bert":
            return [
                {
                    "chunk_id": "c_bert_1",
                    "document_id": "doc_bert",
                    "paper_title": "BERT: Pre-training of Deep Bidirectional Transformers",
                    "page_number": 2,
                    "chunk_index": 1,
                    "text": "BERT introduces bidirectional encoder representations trained with masked language modeling.",
                    "character_count": 94,
                    "distance": 0.15,
                    "similarity_score": 0.85,
                }
            ]
        elif document_id == "doc_gpt":
            return [
                {
                    "chunk_id": "c_gpt_1",
                    "document_id": "doc_gpt",
                    "paper_title": "Improving Language Understanding by Generative Pre-Training",
                    "page_number": 1,
                    "chunk_index": 1,
                    "text": "Generative pre-training uses a causal left-to-right autoregressive language model.",
                    "character_count": 82,
                    "distance": 0.18,
                    "similarity_score": 0.82,
                }
            ]
        return []

    retriever.retrieve.side_effect = fake_retrieve

    mock_store = MagicMock()
    mock_store.get_collection_stats.return_value = {
        "documents": [
            {"document_id": "doc_transformer", "paper_title": "Attention Is All You Need", "chunk_count": 5},
            {"document_id": "doc_bert", "paper_title": "BERT: Pre-training of Deep Bidirectional Transformers", "chunk_count": 5},
            {"document_id": "doc_gpt", "paper_title": "Improving Language Understanding by Generative Pre-Training", "chunk_count": 5},
        ]
    }
    retriever.vector_store = mock_store
    return retriever


@pytest.fixture
def mock_llm_service():
    """Mock LLMService producing grounded comparative response text."""
    llm = MagicMock(spec=LLMService)
    llm.provider = "groq"
    llm.model = "llama-3.3-70b-versatile"
    llm.generate.return_value = (
        "### Comparison Matrix\n"
        "#### Research Problem and Objectives\n"
        "- **Attention Is All You Need**: Replacing recurrence with attention for machine translation [Attention Is All You Need, Page 3].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: Pre-training bidirectional representations for NLP transfer learning [BERT, Page 2].\n\n"
        "#### Proposed Methodologies\n"
        "- **Attention Is All You Need**: Stacked multi-head self-attention encoder-decoder [Attention Is All You Need, Page 3].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: Multi-layer bidirectional Transformer encoder with MLM [BERT, Page 2].\n\n"
        "#### Models and Algorithms\n"
        "- **Attention Is All You Need**: Scaled Dot-Product Attention [Attention Is All You Need, Page 3].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: Masked Language Modeling and Next Sentence Prediction [BERT, Page 2].\n\n"
        "#### Datasets\n"
        "- **Attention Is All You Need**: WMT 2014 English-German and English-French [Attention Is All You Need, Page 7].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: BooksCorpus and English Wikipedia [BERT, Page 4].\n\n"
        "#### Experimental Setup\n"
        "- **Attention Is All You Need**: 8 P100 GPUs with Adam optimizer [Attention Is All You Need, Page 7].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: 16 TPU chips for 4 days [BERT, Page 5].\n\n"
        "#### Performance Metrics and Results\n"
        "- **Attention Is All You Need**: Achieved 28.4 BLEU on En-De [Attention Is All You Need, Page 7].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: Achieved 80.5% GLUE benchmark score [BERT, Page 6].\n\n"
        "#### Key Contributions\n"
        "- **Attention Is All You Need**: First purely attention-based architecture [Attention Is All You Need, Page 1].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: First deeply bidirectional unsupervised representation [BERT, Page 1].\n\n"
        "#### Limitations\n"
        "- **Attention Is All You Need**: Quadratic complexity with sequence length [Attention Is All You Need, Page 6].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: High computational cost of pre-training [BERT, Page 8].\n\n"
        "#### Future Research Directions\n"
        "- **Attention Is All You Need**: Extending attention to vision and audio [Attention Is All You Need, Page 10].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: Multilingual pre-training [BERT, Page 9].\n\n"
        "### Common Approaches\n"
        "Both papers adopt the Transformer self-attention architecture as their foundational building block [Attention Is All You Need, Page 3] [BERT, Page 2].\n\n"
        "### Methodological Differences\n"
        "Attention Is All You Need uses an encoder-decoder architecture for supervised machine translation [Attention Is All You Need, Page 3], "
        "whereas BERT employs an encoder-only architecture trained with self-supervised masked language modeling [BERT, Page 2].\n\n"
        "### Research Gaps\n"
        "Neither paper addresses extreme context scaling beyond standard token windows without quadratic memory growth."
    )
    return llm


# -----------------------------------------------------------------------------
# 1. Comparative Dimensions Configuration Tests
# -----------------------------------------------------------------------------
def test_comparative_dimensions_structure():
    """Verify that all 9 required comparative dimensions are defined."""
    assert len(COMPARATIVE_DIMENSIONS) == 9
    expected_dimensions = [
        "Research Problem and Objectives",
        "Proposed Methodologies",
        "Models and Algorithms",
        "Datasets",
        "Experimental Setup",
        "Performance Metrics and Results",
        "Key Contributions",
        "Limitations",
        "Future Research Directions",
    ]
    for dim in expected_dimensions:
        assert dim in COMPARATIVE_DIMENSIONS
        assert dim in DIMENSION_QUERIES


# -----------------------------------------------------------------------------
# 2. Input Validation Tests
# -----------------------------------------------------------------------------
def test_insufficient_papers_error_single_paper(mock_retriever, mock_llm_service):
    """Ensure comparing a single paper raises InsufficientPapersError."""
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(InsufficientPapersError, match="At least 2 distinct research papers are required"):
        comparator.compare_papers(document_ids=["doc_transformer"])


def test_insufficient_papers_error_duplicate_ids(mock_retriever, mock_llm_service):
    """Ensure passing the same document ID twice raises InsufficientPapersError."""
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(InsufficientPapersError, match="At least 2 distinct research papers are required"):
        comparator.compare_papers(document_ids=["doc_transformer", "doc_transformer"])


def test_paper_not_found_error(mock_retriever, mock_llm_service):
    """Ensure unindexed paper ID raises PaperNotFoundError."""
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(PaperNotFoundError, match="was not found in the vector database"):
        comparator.compare_papers(document_ids=["doc_transformer", "doc_nonexistent_123"])


# -----------------------------------------------------------------------------
# 3. Successful Multi-Paper Comparison Workflow Tests
# -----------------------------------------------------------------------------
def test_compare_two_papers_success(mock_retriever, mock_llm_service):
    """Ensure end-to-end comparative analysis between two papers generates matrix, DataFrame, and text."""
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    res = comparator.compare_papers(
        document_ids=["doc_transformer", "doc_bert"],
    )

    # 1. Verification of papers compared
    assert len(res["document_ids"]) == 2
    assert "doc_transformer" in res["document_ids"]
    assert "doc_bert" in res["document_ids"]

    # 2. Verification of Matrix
    matrix = res["matrix"]
    assert len(matrix) == 9
    for dim in COMPARATIVE_DIMENSIONS:
        assert dim in matrix
        assert "Attention Is All You Need" in matrix[dim]
        assert "BERT: Pre-training of Deep Bidirectional Transformers" in matrix[dim]

    # 3. Verification of DataFrame
    df = res["dataframe"]
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (9, 2)
    assert list(df.index) == COMPARATIVE_DIMENSIONS

    # 4. Verification of Cross-Paper Synthesis Sections
    assert "self-attention architecture" in res["common_approaches"]
    assert "encoder-decoder architecture" in res["methodological_differences"]
    assert "extreme context scaling" in res["research_gaps"]

    # 5. Verification of Citations & Export Report
    assert len(res["citations"]) == 2
    assert "Attention Is All You Need" in res["citations_markdown"]
    assert "BERT" in res["citations_markdown"]
    assert "# Multi-Paper Comparative Matrix" in res["markdown_report"]


def test_compare_three_papers_success(mock_retriever, mock_llm_service):
    """Ensure comparator scales seamlessly to 3 papers."""
    mock_llm_service.generate.return_value = (
        "### Comparison Matrix\n"
        "#### Research Problem and Objectives\n"
        "- **Attention Is All You Need**: Machine translation [Page 1].\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: Bidirectional representations [Page 2].\n"
        "- **Improving Language Understanding by Generative Pre-Training**: Autoregressive representations [Page 1].\n\n"
        "### Common Approaches\nAll 3 papers use Transformer layers.\n\n"
        "### Methodological Differences\nEncoder-decoder vs Encoder vs Decoder.\n\n"
        "### Research Gaps\nCross-modal pretraining."
    )
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    res = comparator.compare_papers(
        document_ids=["doc_transformer", "doc_bert", "doc_gpt"],
    )

    assert len(res["document_ids"]) == 3
    df = res["dataframe"]
    assert df.shape == (9, 3)


def test_compare_papers_with_subset_dimensions(mock_retriever, mock_llm_service):
    """Ensure comparator respects requested subset of dimensions."""
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    subset = ["Datasets", "Limitations", "Key Contributions"]
    res = comparator.compare_papers(
        document_ids=["doc_transformer", "doc_bert"],
        dimensions=subset,
    )

    assert len(res["dimensions"]) == 3
    assert list(res["matrix"].keys()) == subset
    assert res["dataframe"].shape == (3, 2)


def test_missing_information_handling(mock_retriever, mock_llm_service):
    """Ensure missing dimensions are marked with explicit unstated messages."""
    mock_llm_service.generate.return_value = (
        "### Comparison Matrix\n"
        "#### Limitations\n"
        "- **Attention Is All You Need**: Not explicitly stated in the paper.\n"
        "- **BERT: Pre-training of Deep Bidirectional Transformers**: High computational cost [Page 8].\n\n"
        "### Common Approaches\nNone explicitly stated.\n\n"
        "### Methodological Differences\nNone.\n\n"
        "### Research Gaps\nNone."
    )
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    res = comparator.compare_papers(
        document_ids=["doc_transformer", "doc_bert"],
        dimensions=["Limitations"],
    )

    matrix = res["matrix"]
    assert "Not explicitly stated" in matrix["Limitations"]["Attention Is All You Need"]


# -----------------------------------------------------------------------------
# 4. Error Propagation Tests
# -----------------------------------------------------------------------------
def test_comparator_api_key_missing_error(mock_retriever, mock_llm_service):
    """Ensure APIKeyMissingError propagates cleanly."""
    mock_llm_service.generate.side_effect = APIKeyMissingError("API key not set")
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(APIKeyMissingError, match="API key not set"):
        comparator.compare_papers(document_ids=["doc_transformer", "doc_bert"])


def test_comparator_llm_error_propagation(mock_retriever, mock_llm_service):
    """Ensure LLMError propagates cleanly."""
    mock_llm_service.generate.side_effect = LLMError("Quota exceeded")
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(LLMError, match="Quota exceeded"):
        comparator.compare_papers(document_ids=["doc_transformer", "doc_bert"])


def test_comparator_retrieval_error_propagation(mock_retriever, mock_llm_service):
    """Ensure RetrievalError propagates cleanly."""
    mock_retriever.retrieve.side_effect = RetrievalError("Database query failure")
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(RetrievalError, match="Database query failure"):
        comparator.compare_papers(document_ids=["doc_transformer", "doc_bert"])
