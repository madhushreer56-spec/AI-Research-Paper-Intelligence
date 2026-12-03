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


def test_text_cleaner_strips_ieee_watermark():
    """Verify IEEE Xplore license watermarks and non-breaking hyphens are sanitized."""
    from src.text_cleaner import clean_text

    raw = (
        "Model 3 achieved 82.5% AUC\u2011ROC.\n"
        "Authorized licensed use limited to: ACS COLLEGE OF ENGINEERING. "
        "Downloaded on March 23,2026 at 07:10:20 UTC from IEEE Xplore. Restrictions apply.\n"
        "Limitations are discussed next."
    )
    cleaned = clean_text(raw)
    assert "Authorized licensed use limited" not in cleaned
    assert "IEEE Xplore" not in cleaned
    assert "AUC-ROC" in cleaned
    assert "Limitations are discussed next." in cleaned


def test_extract_citations_adds_ids_and_snippets():
    """Verify extract_citations populates 1-based citation_id and snippet excerpts."""
    from utils.citations import extract_citations

    chunks = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "paper_title": "Paper A.pdf",
            "page_number": 4,
            "text": "XGBoost outperformed baseline models on the dataset.",
            "similarity_score": 0.85,
        }
    ]
    cites = extract_citations(chunks)
    assert len(cites) == 1
    assert cites[0]["citation_id"] == 1
    assert "XGBoost" in cites[0]["snippet"]


def test_filter_non_reference_chunks():
    """Verify bibliography chunks are deprioritized for normal queries but retained for reference queries."""
    from utils.citations import filter_non_reference_chunks

    chunks = [
        {
            "chunk_id": "ref_1",
            "text": "REFERENCES [1] J. Doe, 'Paper', IEEE Trans., vol. 5, pp. 10-20, 2022. [2] A. Smith, 'Work', pp. 1-5, doi:10.1109/x.",
        },
        {
            "chunk_id": "body_1",
            "text": "Our proposed framework evaluates three supervised classifiers on 30,000 companies.",
        },
    ]
    filtered = filter_non_reference_chunks(chunks, "What classifiers are used?")
    assert len(filtered) == 1
    assert filtered[0]["chunk_id"] == "body_1"

    ref_filtered = filter_non_reference_chunks(chunks, "List the cited references")
    assert len(ref_filtered) == 2


def test_conversation_auto_title_on_first_user_message(tmp_path):
    """Verify generic 'New Research Chat' is auto-titled from the first user prompt."""
    store = ConversationStore(db_path=tmp_path / "auto_title.db")
    cid = store.create_conversation(title="New Research Chat")
    store.add_message(cid, "user", "What limitations do the authors report in Page 9?")
    conv = store.get_conversation(cid)
    assert conv is not None
    assert conv["title"].startswith("What limitations do the authors report")


def test_retriever_balanced_interleaves_documents():
    """Verify retrieve_balanced ensures equal representation across multiple papers."""
    from src.retriever import Retriever

    mock_vs = MagicMock()
    mock_vs.count.return_value = 20
    mock_emb = MagicMock()
    mock_emb.embed_query.return_value = [0.1] * 384

    def fake_search(query_embedding, top_k=5, document_id=None, filter_doc_ids=None):
        if document_id == "doc_1":
            return [
                {"chunk_id": "d1_c1", "text": "Paper 1 methodology.", "distance": 0.1, "similarity_score": 0.9, "metadata": {"document_id": "doc_1", "paper_title": "P1.pdf", "page_number": 1, "chunk_index": 1}},
                {"chunk_id": "d1_c2", "text": "Paper 1 results.", "distance": 0.2, "similarity_score": 0.8, "metadata": {"document_id": "doc_1", "paper_title": "P1.pdf", "page_number": 2, "chunk_index": 1}},
            ]
        return [
            {"chunk_id": "d2_c1", "text": "Paper 2 digital shadow.", "distance": 0.3, "similarity_score": 0.7, "metadata": {"document_id": "doc_2", "paper_title": "P2.pdf", "page_number": 1, "chunk_index": 1}},
        ]

    mock_vs.search_similar_chunks.side_effect = fake_search
    ret = Retriever(vector_store=mock_vs, embedding_service=mock_emb)
    res = ret.retrieve_balanced("methodology", doc_ids=["doc_1", "doc_2"], per_doc_k=2, max_total=4)
    doc_ids_returned = [r["document_id"] for r in res]
    assert "doc_1" in doc_ids_returned
    assert "doc_2" in doc_ids_returned

