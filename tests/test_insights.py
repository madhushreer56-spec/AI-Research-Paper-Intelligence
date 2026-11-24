"""
Unit Tests for Phase 10: Cross-Paper Research Insights & Trends Engine.
Tests multi-paper trend extraction, recurring problems, common limitations,
publication year detection, chronological evolution vs disclaimer, distinction
between author-stated vs AI-inferred future opportunities, citation preservation,
and error handling.
"""

import pytest
from unittest.mock import MagicMock

from src.insights import (
    ResearchInsightsEngine,
    InsightsError,
    InsufficientPapersError,
    PaperNotFoundError,
    INSIGHTS_SYSTEM_PROMPT,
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
                    "text": "The Transformer uses scaled dot-product attention softmax(QK^T/sqrt(d_k))V.",
                    "character_count": 76,
                    "distance": 0.12,
                    "similarity_score": 0.88,
                },
                {
                    "chunk_id": "c_attn_2",
                    "document_id": "doc_transformer",
                    "paper_title": "Attention Is All You Need",
                    "page_number": 10,
                    "chunk_index": 2,
                    "text": "We plan to extend the Transformer to image, audio and video modalities.",
                    "character_count": 71,
                    "distance": 0.15,
                    "similarity_score": 0.85,
                },
            ]
        elif document_id == "doc_bert":
            return [
                {
                    "chunk_id": "c_bert_1",
                    "document_id": "doc_bert",
                    "paper_title": "BERT: Pre-training of Deep Bidirectional Transformers",
                    "page_number": 2,
                    "chunk_index": 1,
                    "text": "BERT pre-trains deep bidirectional representations using masked language modeling.",
                    "character_count": 83,
                    "distance": 0.14,
                    "similarity_score": 0.86,
                },
                {
                    "chunk_id": "c_bert_2",
                    "document_id": "doc_bert",
                    "paper_title": "BERT: Pre-training of Deep Bidirectional Transformers",
                    "page_number": 9,
                    "chunk_index": 2,
                    "text": "In future work, we will investigate pre-training multilingual representations.",
                    "character_count": 78,
                    "distance": 0.18,
                    "similarity_score": 0.82,
                },
            ]
        return []

    retriever.retrieve.side_effect = fake_retrieve

    mock_store = MagicMock()
    mock_store.get_collection_stats.return_value = {
        "documents": [
            {"document_id": "doc_transformer", "paper_title": "Attention Is All You Need", "chunk_count": 4},
            {"document_id": "doc_bert", "paper_title": "BERT: Pre-training of Deep Bidirectional Transformers", "chunk_count": 4},
        ]
    }
    retriever.vector_store = mock_store
    return retriever


@pytest.fixture
def mock_llm_service():
    """Mock LLMService returning grounded cross-paper meta-analysis."""
    llm = MagicMock(spec=LLMService)
    llm.provider = "groq"
    llm.model = "llama-3.3-70b-versatile"
    llm.generate.return_value = (
        "### 1. Research Trends\n"
        "#### Frequently Used Algorithms and Models\n"
        "- Scaled Dot-Product Attention [Attention Is All You Need, Page 3]\n"
        "- Multi-Head Self-Attention layers [Attention Is All You Need, Page 3] [BERT, Page 2]\n\n"
        "#### Common Methodologies and Frameworks\n"
        "- Transformer encoder architectures with layer normalization and residual connections [Attention Is All You Need, Page 3] [BERT, Page 2]\n\n"
        "#### Frequently Used Datasets and Corpora\n"
        "- WMT 2014 translation corpora [Attention Is All You Need, Page 7]\n"
        "- BooksCorpus and English Wikipedia [BERT, Page 4]\n\n"
        "#### Common Evaluation Metrics\n"
        "- BLEU metric for sequence generation [Attention Is All You Need, Page 7]\n"
        "- GLUE benchmark accuracy and F1 scores [BERT, Page 6]\n\n"
        "#### Emerging Approaches\n"
        "- Unsupervised cloze-style masked pre-training [BERT, Page 2]\n\n"
        "### 2. Recurring Research Problems\n"
        "Both papers target the fundamental challenge of context representation in sequential data. "
        "Attention Is All You Need eliminates sequential recurrence [Attention Is All You Need, Page 1], "
        "while BERT eliminates unidirectional masking to learn bidirectional representations [BERT, Page 2].\n\n"
        "### 3. Common Limitations\n"
        "1. Quadratic memory complexity O(n^2) with respect to input sequence length [Attention Is All You Need, Page 6].\n"
        "2. High computational resource demands requiring dedicated TPU/GPU clusters [Attention Is All You Need, Page 7] [BERT, Page 5].\n\n"
        "### 4. Research Evolution\n"
        "Between 2017 and 2018, research shifted from supervised sequence-to-sequence machine translation (Transformer 2017) "
        "toward self-supervised universal language representation learning (BERT 2018) [Attention Is All You Need, Page 1] [BERT, Page 2].\n\n"
        "### 5. Future Research Opportunities\n"
        "#### Author-Stated Future Directions\n"
        "- Extending attention mechanisms to computer vision and audio [Attention Is All You Need, Page 10].\n"
        "- Investigating multilingual pre-trained representations across languages [BERT, Page 9].\n\n"
        "#### AI-Inferred Research Opportunities\n"
        "- Sub-quadratic linear attention approximations to overcome the shared O(n^2) sequence length bottleneck.\n"
        "- Parameter-efficient fine-tuning (PEFT) to lower pre-training computational overhead.\n\n"
        "### 6. Scope Note\n"
        "Note: These insights and trends are derived exclusively from the selected subset of 2 papers."
    )
    return llm


# -----------------------------------------------------------------------------
# 1. Input Validation Tests
# -----------------------------------------------------------------------------
def test_insufficient_papers_error_single_id(mock_retriever, mock_llm_service):
    """Ensure analyzing a single paper raises InsufficientPapersError."""
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(InsufficientPapersError, match="At least 2 distinct research papers are required"):
        engine.generate_insights(document_ids=["doc_transformer"])


def test_insufficient_papers_error_duplicate_ids(mock_retriever, mock_llm_service):
    """Ensure passing duplicate document IDs raises InsufficientPapersError."""
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(InsufficientPapersError, match="At least 2 distinct research papers are required"):
        engine.generate_insights(document_ids=["doc_transformer", "doc_transformer"])


def test_paper_not_found_error(mock_retriever, mock_llm_service):
    """Ensure missing paper ID raises PaperNotFoundError."""
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(PaperNotFoundError, match="was not found in the vector database"):
        engine.generate_insights(document_ids=["doc_transformer", "doc_missing_999"])


# -----------------------------------------------------------------------------
# 2. Publication Year Detection Tests
# -----------------------------------------------------------------------------
def test_detect_publication_year_from_title(mock_retriever, mock_llm_service):
    """Ensure 4-digit year in title is detected."""
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)
    year = engine.detect_publication_year(text="Sample text", title="Attention Is All You Need (2017)")
    assert year == 2017


def test_detect_publication_year_from_arxiv(mock_retriever, mock_llm_service):
    """Ensure arXiv identifier in text is detected."""
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)
    year = engine.detect_publication_year(text="arXiv:1810.04805v2 [cs.CL] 24 May 2019", title="BERT")
    assert year == 2018


def test_detect_publication_year_missing(mock_retriever, mock_llm_service):
    """Ensure missing year returns None without guessing."""
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)
    year = engine.detect_publication_year(text="No date mentioned anywhere in this abstract.", title="Untitled Paper")
    assert year is None


# -----------------------------------------------------------------------------
# 3. End-to-End Insights Generation Tests
# -----------------------------------------------------------------------------
def test_generate_insights_success_with_years(mock_retriever, mock_llm_service):
    """Ensure full insights generation extracts trends, recurring problems, limitations, and future directions."""
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    res = engine.generate_insights(
        document_ids=["doc_transformer", "doc_bert"],
        publication_years={"doc_transformer": 2017, "doc_bert": 2018},
    )

    assert res["has_chronological_data"] is True
    assert res["publication_years"]["doc_transformer"] == 2017
    assert res["publication_years"]["doc_bert"] == 2018

    # 1. Trends verification
    trends = res["trends"]
    assert "Scaled Dot-Product Attention" in trends["algorithms_and_models"]
    assert "Transformer encoder" in trends["methodologies"]
    assert "WMT 2014" in trends["datasets"]
    assert "BLEU" in trends["evaluation_metrics"]
    assert "masked pre-training" in trends["emerging_approaches"]

    # 2. Recurring Problems
    assert "context representation" in res["recurring_problems"]

    # 3. Common Limitations
    assert "Quadratic memory complexity" in res["common_limitations"]

    # 4. Research Evolution
    assert res["research_evolution"]["available"] is True
    assert "2017" in res["research_evolution"]["content"]
    assert "2018" in res["research_evolution"]["content"]

    # 5. Future Opportunities (Author-Stated vs AI-Inferred)
    future = res["future_opportunities"]
    assert "computer vision and audio" in future["author_stated_directions"]
    assert "Attention Is All You Need, Page 10" in future["author_stated_directions"]
    assert "Sub-quadratic linear attention" in future["ai_inferred_opportunities"]

    # 6. Citations & Report
    assert len(res["citations"]) > 0
    assert "# Cross-Paper Research Insights & Trends Report" in res["markdown_report"]
    assert "Scope Disclaimer" in res["markdown_report"]


def test_generate_insights_without_years_disclaimer(mock_retriever, mock_llm_service):
    """Ensure when publication years are missing, chronological evolution explicitly disclaims temporal trends."""
    mock_llm_service.generate.return_value = (
        "### 1. Research Trends\n"
        "#### Frequently Used Algorithms and Models\n"
        "- Attention layers [Attention Is All You Need, Page 3]\n\n"
        "#### Common Methodologies and Frameworks\n"
        "- Self-attention [BERT, Page 2]\n\n"
        "#### Frequently Used Datasets and Corpora\n"
        "- Wikipedia [BERT, Page 4]\n\n"
        "#### Common Evaluation Metrics\n"
        "- Accuracy [BERT, Page 6]\n\n"
        "#### Emerging Approaches\n"
        "- None explicitly stated.\n\n"
        "### 2. Recurring Research Problems\n"
        "Sequential modeling challenges.\n\n"
        "### 3. Common Limitations\n"
        "High compute requirements.\n\n"
        "### 4. Research Evolution\n"
        "Chronological research evolution cannot be established because publication-year metadata is unavailable or insufficient for the selected papers. Temporal progression has not been inferred to maintain empirical fidelity.\n\n"
        "### 5. Future Research Opportunities\n"
        "#### Author-Stated Future Directions\n"
        "- Multilingual pre-training [BERT, Page 9].\n\n"
        "#### AI-Inferred Research Opportunities\n"
        "- Lowering compute overhead.\n\n"
        "### 6. Scope Note\nNote: Subset analysis."
    )
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    res = engine.generate_insights(
        document_ids=["doc_transformer", "doc_bert"],
        publication_years={"doc_transformer": None, "doc_bert": None},
    )

    assert res["has_chronological_data"] is False
    assert res["research_evolution"]["available"] is False
    assert "cannot be established" in res["research_evolution"]["content"]


def test_distinction_between_author_stated_and_ai_inferred_directions(mock_retriever, mock_llm_service):
    """Verify author-stated future directions are strictly separated from AI-inferred directions."""
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    res = engine.generate_insights(
        document_ids=["doc_transformer", "doc_bert"],
    )

    future = res["future_opportunities"]
    assert "author_stated_directions" in future
    assert "ai_inferred_opportunities" in future
    # Author stated must contain in-text citation
    assert "Page" in future["author_stated_directions"]
    # AI inferred does not cite speculative pages
    assert "Sub-quadratic" in future["ai_inferred_opportunities"]


def test_empty_retrieval_handling(mock_retriever, mock_llm_service):
    """Ensure empty retrieval returns graceful missing data indicators."""
    mock_retriever.retrieve.return_value = []
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    res = engine.generate_insights(
        document_ids=["doc_transformer", "doc_bert"],
    )

    assert "trends" in res
    assert "recurring_problems" in res
    assert "common_limitations" in res


# -----------------------------------------------------------------------------
# 4. Error Propagation Tests
# -----------------------------------------------------------------------------
def test_insights_api_key_missing_error(mock_retriever, mock_llm_service):
    """Ensure APIKeyMissingError from LLM service propagates cleanly."""
    mock_llm_service.generate.side_effect = APIKeyMissingError("API key not set")
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(APIKeyMissingError, match="API key not set"):
        engine.generate_insights(document_ids=["doc_transformer", "doc_bert"])


def test_insights_llm_error_propagation(mock_retriever, mock_llm_service):
    """Ensure LLMError from LLM service propagates cleanly."""
    mock_llm_service.generate.side_effect = LLMError("Rate limit exceeded")
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(LLMError, match="Rate limit exceeded"):
        engine.generate_insights(document_ids=["doc_transformer", "doc_bert"])


def test_insights_retrieval_error_propagation(mock_retriever, mock_llm_service):
    """Ensure RetrievalError from Retriever propagates cleanly."""
    mock_retriever.retrieve.side_effect = RetrievalError("Database query failed")
    engine = ResearchInsightsEngine(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(RetrievalError, match="Database query failed"):
        engine.generate_insights(document_ids=["doc_transformer", "doc_bert"])
