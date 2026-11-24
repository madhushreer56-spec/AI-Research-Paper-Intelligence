"""
Unit Tests for Phase 7: RAG Pipeline and Citation Extraction.
Tests context construction, citations extraction, prompt formatting,
grounded generation, zero-context fallbacks, query validation, and error propagation.
"""

import pytest
from unittest.mock import MagicMock

from src.rag_pipeline import RAGPipeline, DEFAULT_SYSTEM_PROMPT
from src.retriever import Retriever, InvalidQueryError, RetrievalError
from src.llm_service import LLMService, LLMError, APIKeyMissingError
from utils.citations import (
    build_rag_context,
    extract_citations,
    format_citations_markdown,
)


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------
@pytest.fixture
def sample_retrieved_chunks():
    """Sample ranked chunks returned by Retriever."""
    return [
        {
            "chunk_id": "doc_attention_p2_c1",
            "document_id": "doc_attention",
            "paper_title": "Attention Is All You Need",
            "page_number": 2,
            "chunk_index": 1,
            "text": "The Transformer uses scaled dot-product attention instead of additive attention.",
            "character_count": 80,
            "distance": 0.15,
            "similarity_score": 0.85,
        },
        {
            "chunk_id": "doc_attention_p2_c2",
            "document_id": "doc_attention",
            "paper_title": "Attention Is All You Need",
            "page_number": 2,
            "chunk_index": 2,
            "text": "We compute the attention function on a set of queries simultaneously, packed into matrix Q.",
            "character_count": 91,
            "distance": 0.10,
            "similarity_score": 0.90,  # Higher score on same page
        },
        {
            "chunk_id": "doc_attention_p3_c1",
            "document_id": "doc_attention",
            "paper_title": "Attention Is All You Need",
            "page_number": 3,
            "chunk_index": 1,
            "text": "Multi-head attention allows the model to jointly attend to information from different representation subspaces.",
            "character_count": 111,
            "distance": 0.20,
            "similarity_score": 0.80,
        },
    ]


@pytest.fixture
def mock_retriever(sample_retrieved_chunks):
    """Mock Retriever returning sample chunks."""
    retriever = MagicMock(spec=Retriever)
    retriever.retrieve.return_value = sample_retrieved_chunks
    return retriever


@pytest.fixture
def mock_llm_service():
    """Mock LLMService returning grounded generated answers."""
    llm = MagicMock(spec=LLMService)
    llm.provider = "groq"
    llm.model = "llama-3.3-70b-versatile"
    llm.generate.return_value = (
        "The Transformer uses scaled dot-product attention [Attention Is All You Need, Page 2] "
        "and multi-head attention to project queries, keys, and values [Attention Is All You Need, Page 3]."
    )
    return llm


# -----------------------------------------------------------------------------
# 1. Utility Functions Tests (utils/citations.py)
# -----------------------------------------------------------------------------
def test_build_rag_context_formatting(sample_retrieved_chunks):
    """Ensure context passages contain passage headers, source document, page, and content."""
    context = build_rag_context(sample_retrieved_chunks)

    assert "--- [Passage 1] ---" in context
    assert "--- [Passage 2] ---" in context
    assert "--- [Passage 3] ---" in context
    assert "Source Document: Attention Is All You Need" in context
    assert "Page Number: 2 (Chunk #1)" in context
    assert "scaled dot-product attention" in context


def test_build_rag_context_empty():
    """Ensure empty chunks list produces an informative fallback string."""
    context = build_rag_context([])
    assert context == "[No supporting passages found in uploaded documents]"


def test_extract_citations_deduplication(sample_retrieved_chunks):
    """
    Ensure citations are deduplicated by (paper_title, page_number)
    and keep the highest similarity score.
    """
    citations = extract_citations(sample_retrieved_chunks)

    # 3 chunks total, but 2 are on Page 2 and 1 on Page 3 -> Should yield 2 citations
    assert len(citations) == 2

    # Check Page 2 citation has the higher score (0.90, not 0.85)
    page_2_cite = next(c for c in citations if c["page_number"] == 2)
    assert page_2_cite["similarity_score"] == 0.90
    assert page_2_cite["paper_title"] == "Attention Is All You Need"

    page_3_cite = next(c for c in citations if c["page_number"] == 3)
    assert page_3_cite["similarity_score"] == 0.80


def test_format_citations_markdown(sample_retrieved_chunks):
    """Ensure markdown output formats bulleted list with paper titles and percentages."""
    citations = extract_citations(sample_retrieved_chunks)
    md = format_citations_markdown(citations)

    assert "- **[1] Attention Is All You Need**" in md
    assert "Page 2" in md
    assert "Relevance: 90.0%" in md
    assert "Page 3" in md
    assert "Relevance: 80.0%" in md


def test_format_citations_markdown_empty():
    """Ensure empty citations list produces empty fallback markdown."""
    md = format_citations_markdown([])
    assert md == "*No verified source citations available.*"


# -----------------------------------------------------------------------------
# 2. RAG Pipeline Core Workflow Tests
# -----------------------------------------------------------------------------
def test_rag_pipeline_initialization(mock_retriever, mock_llm_service):
    """Ensure RAGPipeline initializes properly with injected components."""
    pipeline = RAGPipeline(
        retriever=mock_retriever,
        llm_service=mock_llm_service,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
    )
    assert pipeline.retriever is mock_retriever
    assert pipeline.llm_service is mock_llm_service
    assert pipeline.system_prompt == DEFAULT_SYSTEM_PROMPT


def test_rag_pipeline_successful_answer(mock_retriever, mock_llm_service, sample_retrieved_chunks):
    """Ensure complete pipeline coordinates retrieval, context building, LLM generation, and citations."""
    pipeline = RAGPipeline(
        retriever=mock_retriever,
        llm_service=mock_llm_service,
    )

    query = "What attention mechanism does the Transformer use?"
    response = pipeline.answer_question(
        query=query,
        top_k=3,
        document_id="doc_attention",
        min_similarity=0.7,
    )

    # 1. Verify Retriever was called with expected arguments
    mock_retriever.retrieve.assert_called_once_with(
        query=query,
        top_k=3,
        document_id="doc_attention",
        min_similarity=0.7,
    )

    # 2. Verify LLM was called with user prompt containing the question and context
    mock_llm_service.generate.assert_called_once()
    call_args = mock_llm_service.generate.call_args
    assert query in call_args.kwargs["prompt"]
    assert "scaled dot-product attention" in call_args.kwargs["prompt"]
    assert call_args.kwargs["system_prompt"] == DEFAULT_SYSTEM_PROMPT

    # 3. Verify response dictionary structure
    assert response["query"] == query
    assert "scaled dot-product attention" in response["answer"]
    assert response["has_context"] is True
    assert len(response["citations"]) == 2
    assert "Relevance: 90.0%" in response["citations_markdown"]
    assert len(response["retrieved_chunks"]) == 3
    assert response["provider"] == "groq"
    assert response["model"] == "llama-3.3-70b-versatile"


def test_rag_pipeline_empty_query_raises_error(mock_retriever, mock_llm_service):
    """Ensure empty or whitespace queries raise InvalidQueryError."""
    pipeline = RAGPipeline(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(InvalidQueryError, match="Query cannot be empty"):
        pipeline.answer_question("")

    with pytest.raises(InvalidQueryError, match="Query cannot be empty"):
        pipeline.answer_question("   \t  ")


def test_rag_pipeline_zero_context_handling(mock_retriever, mock_llm_service):
    """
    Ensure when no chunks are retrieved (e.g. out of domain query or strict threshold),
    the pipeline returns the default refusal message without calling the LLM.
    """
    mock_retriever.retrieve.return_value = []
    pipeline = RAGPipeline(retriever=mock_retriever, llm_service=mock_llm_service)

    response = pipeline.answer_question("What is the recipe for chocolate cake?")

    # LLM must NOT be called when context is empty (preserves quota & prevents hallucinations)
    mock_llm_service.generate.assert_not_called()

    assert response["has_context"] is False
    assert "could not find sufficient supporting information" in response["answer"]
    assert response["citations"] == []
    assert response["retrieved_chunks"] == []


def test_rag_pipeline_retriever_error_propagation(mock_retriever, mock_llm_service):
    """Ensure errors from the retriever bubble up cleanly."""
    mock_retriever.retrieve.side_effect = RetrievalError("Vector store search failed")
    pipeline = RAGPipeline(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(RetrievalError, match="Vector store search failed"):
        pipeline.answer_question("Test query")


def test_rag_pipeline_llm_missing_api_key_error(mock_retriever, mock_llm_service):
    """Ensure APIKeyMissingError from LLM service propagates cleanly."""
    mock_llm_service.generate.side_effect = APIKeyMissingError("API key not set")
    pipeline = RAGPipeline(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(APIKeyMissingError, match="API key not set"):
        pipeline.answer_question("What is self-attention?")


def test_rag_pipeline_llm_error_propagation(mock_retriever, mock_llm_service):
    """Ensure LLMError from LLM service propagates cleanly."""
    mock_llm_service.generate.side_effect = LLMError("Rate limit exceeded")
    pipeline = RAGPipeline(retriever=mock_retriever, llm_service=mock_llm_service)

    with pytest.raises(LLMError, match="Rate limit exceeded"):
        pipeline.answer_question("What is self-attention?")
