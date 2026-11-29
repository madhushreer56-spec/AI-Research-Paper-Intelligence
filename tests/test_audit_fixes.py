"""
Unit and Integration Tests for ResearchMate AI Technical Audit Fixes.
Verifies:
1. Conversation history in RAGPipeline.answer_question.
2. Multi-paper literature review retrieval without filter_doc_ids errors.
3. Structured summarizer content/summary access.
4. Duplicate message suppression in ConversationStore.
5. Multi-paper comparative analysis report structure.
"""

from unittest.mock import MagicMock, patch
import pytest

from src.rag_pipeline import RAGPipeline
from src.summarizer import PaperSummarizer, CANONICAL_DIMENSIONS
from src.research_tools import ResearchToolsEngine
from src.comparator import PaperComparator
from src.conversation_store import ConversationStore
from src.retriever import Retriever
from src.llm_service import LLMService


@pytest.fixture
def mock_retriever():
    retriever = MagicMock(spec=Retriever)
    sample_chunk = {
        "chunk_id": "c1",
        "document_id": "doc_1",
        "paper_title": "Paper One",
        "page_number": 2,
        "text": "The proposed architecture utilizes transformer blocks with self-attention.",
        "similarity_score": 0.88,
    }
    retriever.retrieve.return_value = [sample_chunk]
    return retriever


@pytest.fixture
def mock_llm():
    llm = MagicMock(spec=LLMService)
    llm.provider = "groq"
    llm.model = "openai/gpt-oss-120b"
    llm.generate.return_value = "The architecture uses transformer blocks [Paper One, Page 2]."
    return llm


def test_rag_pipeline_conversation_history(mock_retriever, mock_llm):
    """Verify that conversation_history keyword argument is accepted and included in prompt."""
    pipeline = RAGPipeline(retriever=mock_retriever, llm_service=mock_llm)
    history = [
        ("user", "What is the model?"),
        ("assistant", "It is a Transformer model."),
    ]
    res = pipeline.answer_question(
        query="What are its benefits?",
        conversation_history=history,
    )
    assert res["query"] == "What are its benefits?"
    assert "transformer blocks" in res["answer"]
    assert len(res["citations"]) == 1

    # Verify LLM was invoked with user prompt containing conversation context
    call_args = mock_llm.generate.call_args
    prompt_sent = call_args.kwargs["prompt"]
    assert "Recent Conversation Context:" in prompt_sent
    assert "User: What is the model?" in prompt_sent
    assert "Assistant: It is a Transformer model." in prompt_sent


def test_literature_review_retrieves_context(mock_retriever, mock_llm):
    """Verify literature review coordinates multi-paper retrieval without TypeError."""
    engine = ResearchToolsEngine(retriever=mock_retriever, llm_service=mock_llm)
    res = engine.generate_literature_review(doc_ids=["doc_1", "doc_2"])
    assert "review_markdown" in res
    assert res["review_markdown"] != "Insufficient document context was retrieved to construct a literature review."
    assert len(res["citations"]) >= 1


def test_summarizer_dimensions_keys(mock_retriever, mock_llm):
    """Verify that summarizer dimensions output dictionary has both 'content' and 'summary'."""
    mock_llm.generate.return_value = (
        "### Overall Summary\nExecutive overview.\n\n"
        "### Structured Dimensions\n"
        "#### Research Problem and Objective\nProblem statement [Paper One, Page 2].\n\n"
        "#### Proposed Methodology\nMethodology details [Paper One, Page 2].\n\n"
    )
    summarizer = PaperSummarizer(retriever=mock_retriever, llm_service=mock_llm)
    res = summarizer.summarize_paper(document_id="doc_1", paper_title="Paper One")
    dims = res["dimensions"]
    assert "Research Problem and Objective" in dims
    problem_dim = dims["Research Problem and Objective"]
    assert "content" in problem_dim
    assert "summary" in problem_dim
    assert problem_dim["content"] == problem_dim["summary"]
    assert "Problem statement" in problem_dim["content"]


def test_conversation_store_duplicate_prevention(tmp_path):
    """Verify that consecutive identical messages are not stored twice."""
    db_path = tmp_path / "test_chat.db"
    store = ConversationStore(db_path=db_path)
    conv_id = store.create_conversation("Test Chat")

    # Add user message
    msg1 = store.add_message(conv_id, "user", "Hello AI")
    # Add identical user message again immediately
    msg2 = store.add_message(conv_id, "user", "Hello AI")

    assert msg1["id"] == msg2["id"]
    messages = store.get_messages(conv_id)
    assert len(messages) == 1


def test_comparator_returns_markdown_report_and_export(mock_retriever, mock_llm):
    """Verify that PaperComparator returns both markdown_report and markdown_export."""
    mock_llm.generate.return_value = (
        "### Comparison Matrix\n"
        "#### Research Problem and Objectives\n"
        "- **Paper 1**: Problem 1 [Paper 1, Page 1]\n"
        "- **Paper 2**: Problem 2 [Paper 2, Page 2]\n\n"
        "### Common Approaches & Methodological Patterns\nCommon themes.\n\n"
        "### Methodological Differences & Trade-offs\nDifferences.\n\n"
        "### Research Gaps & Future Directions\nGaps.\n"
    )
    comparator = PaperComparator(retriever=mock_retriever, llm_service=mock_llm)
    res = comparator.compare_papers(
        ["doc_1", "doc_2"],
        paper_titles={"doc_1": "Paper 1", "doc_2": "Paper 2"},
    )
    assert "markdown_report" in res
    assert "markdown_export" in res
    assert res["markdown_report"] == res["markdown_export"]
    assert "Comparison Matrix" in res["markdown_report"]
