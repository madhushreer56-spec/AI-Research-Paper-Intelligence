"""
Unit Tests for ResearchToolsEngine.

Verifies literature review synthesis, methodology explanation,
quiz generation, and report export formatting.
"""

from unittest.mock import MagicMock
import pytest

from src.research_tools import (
    ResearchToolsEngine,
    InsufficientDocumentsError,
)


@pytest.fixture
def mock_tools_deps():
    """Create mock Retriever and LLMService."""
    retriever = MagicMock()
    llm = MagicMock()
    return retriever, llm


@pytest.fixture
def sample_chunks():
    """Sample passages returned by retriever."""
    return [
        {
            "chunk_id": "c1",
            "document_id": "doc1",
            "paper_title": "Attention Paper.pdf",
            "page_number": 3,
            "text": "The Transformer uses scaled dot-product attention.",
            "similarity_score": 0.89,
        },
        {
            "chunk_id": "c2",
            "document_id": "doc2",
            "paper_title": "BERT Paper.pdf",
            "page_number": 4,
            "text": "BERT introduces bidirectional encoder representations from Transformers.",
            "similarity_score": 0.85,
        },
    ]


def test_literature_review_success(mock_tools_deps, sample_chunks):
    """Verify literature review generation across multiple documents."""
    retriever, llm = mock_tools_deps
    retriever.retrieve.return_value = sample_chunks
    llm.generate.return_value = "# Academic Literature Review\nComprehensive overview..."

    engine = ResearchToolsEngine(retriever=retriever, llm_service=llm)
    result = engine.generate_literature_review(doc_ids=["doc1", "doc2"])

    assert "review_markdown" in result
    assert "Academic Literature Review" in result["review_markdown"]
    assert len(result["citations"]) >= 1
    llm.generate.assert_called_once()


def test_literature_review_empty_docs_raises_error(mock_tools_deps):
    """Verify literature review raises error when no documents are provided."""
    retriever, llm = mock_tools_deps
    engine = ResearchToolsEngine(retriever=retriever, llm_service=llm)

    with pytest.raises(InsufficientDocumentsError):
        engine.generate_literature_review(doc_ids=[])


def test_explain_methodology(mock_tools_deps, sample_chunks):
    """Verify methodology explanation in both technical and beginner-friendly modes."""
    retriever, llm = mock_tools_deps
    retriever.retrieve.return_value = sample_chunks
    llm.generate.return_value = "## Methodology Breakdown\n1. Core Concept..."

    engine = ResearchToolsEngine(retriever=retriever, llm_service=llm)

    # Beginner friendly mode
    res_beginner = engine.explain_methodology(doc_id="doc1", beginner_friendly=True)
    assert res_beginner["beginner_friendly"] is True
    assert "explanation_markdown" in res_beginner

    # Technical mode
    res_tech = engine.explain_methodology(doc_id="doc1", beginner_friendly=False)
    assert res_tech["beginner_friendly"] is False


def test_generate_quiz(mock_tools_deps, sample_chunks):
    """Verify quiz generation produces formatted MCQs and concept questions."""
    retriever, llm = mock_tools_deps
    retriever.retrieve.return_value = sample_chunks
    llm.generate.return_value = "### Question 1: What is attention?\nA) Option A\nB) Option B"

    engine = ResearchToolsEngine(retriever=retriever, llm_service=llm)
    quiz_res = engine.generate_quiz(doc_id="doc1", num_questions=3)

    assert "quiz_markdown" in quiz_res
    assert "Question 1" in quiz_res["quiz_markdown"]
    assert len(quiz_res["citations"]) >= 1


def test_format_export_report():
    """Verify Markdown export report formatting with citations."""
    sample_cits = [
        {"paper_title": "Attention Paper.pdf", "page_number": 3, "similarity_score": 0.88}
    ]
    report = ResearchToolsEngine.format_export_report(
        title="Literature Review on Attention",
        content="This is the review content.",
        report_type="Literature Review",
        citations=sample_cits,
    )

    assert "# Literature Review on Attention" in report
    assert "ResearchMate AI" in report
    assert "This is the review content." in report
    assert "Attention Paper.pdf" in report
    assert "Page 3" in report
