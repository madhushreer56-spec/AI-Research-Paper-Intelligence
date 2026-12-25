"""
Unit and Integration Tests for:
1. Clean answer rendering without repetitive inline citations.
2. Accurate source metadata preservation and intelligent aggregation.
3. Duplicate reference removal and consecutive vs non-consecutive page ranges.
4. Safe handling of missing/invalid page metadata and empty reference suppression.
5. Copy Answer formatting (plain text + rich HTML) excluding source metadata while preserving structure.
6. Intelligent handling of optional vs essential unavailable information.
7. Consistent rendering across all seven research operations.
"""

from unittest.mock import MagicMock

from src.llm_service import LLMService
from src.rag_pipeline import RAGPipeline
from src.retriever import Retriever
from utils.answer_formatter import (
    build_clean_copy_text,
    clean_answer_markdown,
    format_comparison_for_display,
    format_insights_for_display,
    format_summary_for_display,
    markdown_to_clean_plain_text,
    markdown_to_rich_html,
    should_preserve_missing_notice,
)
from utils.citations import (
    aggregate_source_references,
    extract_citations,
    format_aggregated_sources_markdown,
    format_page_ranges,
    parse_page_numbers,
)


def test_clean_answer_removes_repetitive_inline_citations_and_preserves_markdown():
    """Ensure repetitive inline [Paper.pdf, Page X] tags are stripped while preserving links and structure."""
    raw = (
        "### Key Findings\n\n"
        "The detection model achieves 94.2% precision [Discovery_of_AI_ML_Supply_Chain.pdf, Page 3-4].\n"
        "- Evaluates static analysis pipelines [Discovery_of_AI_ML_Supply_Chain.pdf, Page 5] .\n"
        "- Supports [external reference](https://example.com) cleanly.\n"
    )
    cleaned = clean_answer_markdown(raw)

    assert "Discovery_of_AI_ML_Supply_Chain.pdf" not in cleaned
    assert "Page 3-4" not in cleaned
    assert "Page 5" not in cleaned
    assert "### Key Findings" in cleaned
    assert "The detection model achieves 94.2% precision." in cleaned
    assert "- Evaluates static analysis pipelines." in cleaned
    assert "[external reference](https://example.com)" in cleaned


def test_source_metadata_preserved_in_rag_pipeline():
    """Verify RAGPipeline strips inline clutter from answer while preserving internal citations metadata."""
    chunks = [
        {
            "chunk_id": "c1",
            "document_id": "doc_auto",
            "paper_title": "Automotive CPS Security.pdf",
            "page_number": 3,
            "chunk_index": 1,
            "text": "Supply chain attacks target firmware dependencies.",
            "similarity_score": 0.91,
        },
        {
            "chunk_id": "c2",
            "document_id": "doc_auto",
            "paper_title": "Automotive CPS Security.pdf",
            "page_number": 4,
            "chunk_index": 1,
            "text": "Adversarial ML models introduce poisoning risks.",
            "similarity_score": 0.87,
        },
    ]
    retriever = MagicMock(spec=Retriever)
    retriever.retrieve.return_value = chunks
    llm = MagicMock(spec=LLMService)
    llm.provider = "groq"
    llm.model = "openai/gpt-oss-120b"
    llm.generate.return_value = (
        "Supply chain attacks target firmware [Automotive CPS Security.pdf, Page 3] "
        "and ML models face poisoning risks [Automotive CPS Security.pdf, Page 4]."
    )

    pipeline = RAGPipeline(retriever=retriever, llm_service=llm)
    res = pipeline.answer_question("What risks are discussed?")

    assert "Automotive CPS Security.pdf" not in res["answer"]
    assert "Supply chain attacks target firmware and ML models face poisoning risks." == res["answer"]
    assert len(res["citations"]) == 2
    assert res["citations"][0]["document_id"] == "doc_auto"
    assert res["citations"][0]["page_number"] == 3
    assert res["citations"][1]["page_number"] == 4


def test_duplicate_removal_and_consecutive_page_range_aggregation():
    """Verify exact specification: Document A (3,3,4) -> Pages 3–4; Document B (5,5) -> Page 5."""
    citations = [
        {"document_id": "doc_a", "paper_title": "Document A", "page_number": 3, "similarity_score": 0.8},
        {"document_id": "doc_a", "paper_title": "Document A", "page_number": 3, "similarity_score": 0.9},
        {"document_id": "doc_a", "paper_title": "Document A", "page_number": 4, "similarity_score": 0.85},
        {"document_id": "doc_b", "paper_title": "Document B", "page_number": 5, "similarity_score": 0.88},
        {"document_id": "doc_b", "paper_title": "Document B", "page_number": 5, "similarity_score": 0.72},
    ]

    aggregated = aggregate_source_references(citations)
    assert len(aggregated) == 2
    assert aggregated[0]["paper_title"] == "Document A"
    assert aggregated[0]["pages"] == [3, 4]
    assert aggregated[0]["page_label"] == "Pages 3–4"
    assert aggregated[0]["similarity_score"] == 0.9

    assert aggregated[1]["paper_title"] == "Document B"
    assert aggregated[1]["pages"] == [5]
    assert aggregated[1]["page_label"] == "Page 5"

    md = format_aggregated_sources_markdown(citations)
    assert md == "1. **Document A** — Pages 3–4\n2. **Document B** — Page 5"


def test_non_consecutive_ranges_and_separate_documents_never_merge():
    """Verify non-consecutive pages stay separated and distinct documents never combine."""
    assert format_page_ranges([7, 2, 4, 3, 10, 11, 4]) == "Pages 2–4, 7, 10–11"

    citations = [
        {"document_id": "doc_1", "paper_title": "Shared Title.pdf", "page_number": 3},
        {"document_id": "doc_2", "paper_title": "Shared Title.pdf", "page_number": 4},
    ]
    aggregated = aggregate_source_references(citations)
    assert len(aggregated) == 2
    assert aggregated[0]["pages"] == [3]
    assert aggregated[1]["pages"] == [4]


def test_missing_and_invalid_page_metadata_handled_safely():
    """Verify missing/invalid page numbers never crash or fabricate Page 1."""
    assert parse_page_numbers(None) == []
    assert parse_page_numbers("") == []
    assert parse_page_numbers(-3) == []
    assert parse_page_numbers(0) == []
    assert parse_page_numbers(True) == []
    assert parse_page_numbers("unknown") == []
    assert parse_page_numbers("Pages 3-4, 6") == [3, 4, 6]

    chunks = [
        {"chunk_id": "x1", "document_id": "doc_x", "paper_title": "Paper X.pdf", "page_number": None, "text": "Content"}
    ]
    cits = extract_citations(chunks)
    assert len(cits) == 1
    assert cits[0]["page_number"] is None

    md = format_aggregated_sources_markdown(cits)
    assert md == "1. **Paper X.pdf**"


def test_empty_reference_section_suppression():
    """Verify empty or metadata-less citations produce empty string so UI suppresses the expander."""
    assert aggregate_source_references([]) == []
    assert format_aggregated_sources_markdown([]) == ""
    assert format_aggregated_sources_markdown([{"paper_title": "", "document_id": ""}]) == ""


def test_copy_answer_excludes_source_metadata_and_preserves_structure():
    """Verify Copy Answer removes sources, filenames, page numbers, doc IDs while preserving structure."""
    raw_report = (
        "## Overview\n\n"
        "The study evaluates neural defenses (ID: doc_abc123) [DefensePaper.pdf, Page 2].\n\n"
        "### Pipeline Stages\n"
        "1. Static dependency graph construction.\n"
        "2. Runtime anomaly scoring.\n\n"
        "- Precision: 92%\n"
        "- Recall: 89%\n\n"
        "| Model | F1 |\n"
        "| --- | --- |\n"
        "| RF | 0.90 |\n\n"
        "## Sources & References\n"
        "1. **DefensePaper.pdf** — Page 2\n"
    )

    copy_md = build_clean_copy_text(raw_report)
    assert "Sources & References" not in copy_md
    assert "DefensePaper.pdf" not in copy_md
    assert "Page 2" not in copy_md
    assert "doc_abc123" not in copy_md
    assert "## Overview" in copy_md
    assert "1. Static dependency graph construction." in copy_md
    assert "- Precision: 92%" in copy_md
    assert "| RF | 0.90 |" in copy_md

    rich_html = markdown_to_rich_html(copy_md)
    assert "<h2>Overview</h2>" in rich_html
    assert "<ol><li>Static dependency graph construction.</li>" in rich_html
    assert "<ul><li>Precision: 92%</li>" in rich_html
    assert "<table" in rich_html and "<td>RF</td>" in rich_html

    plain = markdown_to_clean_plain_text(copy_md)
    assert "##" not in plain
    assert "Overview" in plain
    assert "1. Static dependency graph construction." in plain
    assert "• Precision: 92%" in plain
    assert "RF | 0.90" in plain


def test_optional_missing_info_omitted_vs_essential_missing_disclosed():
    """Verify optional unavailable details are omitted while essential missing disclosures remain."""
    raw_with_optional = (
        "### Proposed Methodology\n"
        "Uses graph neural networks for vulnerability detection.\n\n"
        "### Dataset Description\n"
        "Not explicitly stated in the retrieved passages of this paper.\n\n"
        "### Limitations\n"
        "- **Sample Size**: The paper does not mention this.\n"
        "- Requires substantial memory during graph construction.\n"
    )
    cleaned_optional = clean_answer_markdown(raw_with_optional, preserve_missing_notice=False)
    assert "Proposed Methodology" in cleaned_optional
    assert "Dataset Description" not in cleaned_optional
    assert "Not explicitly stated" not in cleaned_optional
    assert "does not mention this" not in cleaned_optional
    assert "Requires substantial memory during graph construction." in cleaned_optional

    # Essential missing info query preserves explicit notice
    assert should_preserve_missing_notice("Does the paper mention the exact dataset size?", has_context=True) is True
    assert should_preserve_missing_notice("What algorithm is used?", has_context=True) is False
    assert should_preserve_missing_notice("What algorithm is used?", has_context=False) is True

    essential_answer = "The paper does not mention the exact dataset size."
    kept = build_clean_copy_text(
        essential_answer,
        query="Does the paper mention the exact dataset size?",
        has_context=True,
    )
    assert "does not mention the exact dataset size" in kept


def test_all_seven_research_operations_consistent_clean_formatting():
    """Verify Chat, Summary, Comparison, Literature Review, Research Gaps, Methodology, and Key Findings."""
    # 1. Summary
    sum_res = {
        "has_context": True,
        "overall_summary": "A novel graph pipeline [PaperA.pdf, Page 1].",
        "dimensions": {
            "Research Problem and Objective": {"content": "Detects supply chain flaws [PaperA.pdf, Page 2]."},
            "Dataset Description": {"content": "Not explicitly stated in the retrieved passages of this paper."},
        },
    }
    sum_out = format_summary_for_display("Paper A", sum_res)
    assert "PaperA.pdf" not in sum_out
    assert "Dataset Description" not in sum_out
    assert "Detects supply chain flaws." in sum_out

    # 2. Comparison
    comp_res = {
        "paper_titles": {"d1": "Paper A", "d2": "Paper B"},
        "dimensions": ["Methodology", "Limitations"],
        "matrix": {
            "Methodology": {"Paper A": "GNN [Paper A, Page 3]", "Paper B": "CNN [Paper B, Page 4]"},
            "Limitations": {"Paper A": "Not explicitly stated in the paper.", "Paper B": "High latency [Paper B, Page 8]"},
        },
        "common_approaches": "Both inspect dependencies [Paper A, Page 2].",
        "methodological_differences": "GNN vs CNN.",
        "research_gaps": "Not explicitly stated in the paper.",
    }
    comp_out = format_comparison_for_display(comp_res)
    assert "| **Methodology** | GNN | CNN |" in comp_out
    assert "| **Limitations** | — | High latency |" in comp_out
    assert "Not explicitly stated" not in comp_out
    assert "Verified Source Citations" not in comp_out

    # 3. Research Gaps (multi-paper insights)
    insights_res = {
        "trends": {
            "algorithms_and_models": "Transformer encoders [Paper A, Page 3].",
            "datasets": "Not explicitly stated in the retrieved passages.",
        },
        "recurring_problems": "Scalability bottlenecks.",
        "common_limitations": "Memory overhead.",
        "research_evolution": {"available": False, "content": "Chronological research evolution cannot be established because publication-year metadata is unavailable."},
        "future_opportunities": {
            "author_stated_directions": "Lightweight pruning [Paper B, Page 9].",
            "ai_inferred_opportunities": "Cross-domain benchmark standardization.",
        },
    }
    gaps_out = format_insights_for_display(insights_res)
    assert "Transformer encoders." in gaps_out
    assert "Frequently Used Datasets" not in gaps_out
    assert "Author-Stated Future Directions" in gaps_out
    assert "AI-Inferred Research Opportunities" in gaps_out
    assert "Page 9" not in gaps_out

    # 4. Literature Review, Methodology, Key Findings, Chat RAG
    for sample in (
        "### Literature Review\nAnalyzes security [PaperA.pdf, Page 2].\n\n## Verified Source Citations\n- [1] PaperA.pdf",
        "### Methodology\nUses SBOM parsing [PaperA.pdf, Page 4].",
        "### Key Findings\nAchieves 95% accuracy [PaperA.pdf, Page 6].\n\n**Sources & References**\n- PaperA.pdf",
        "The baseline accuracy is 88% [PaperA.pdf, Page 5].\n\nSources & References:\n1. PaperA.pdf",
    ):
        cleaned = build_clean_copy_text(sample)
        assert "PaperA.pdf" not in cleaned
        assert "Verified Source Citations" not in cleaned
        assert "Sources & References" not in cleaned
