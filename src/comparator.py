"""
Multi-Paper Comparative Matrix Module.

Orchestrates multi-paper academic comparison across 9 canonical dimensions:
1. Research problem and objectives
2. Proposed methodologies
3. Models and algorithms
4. Datasets
5. Experimental setup
6. Performance metrics and results
7. Key contributions
8. Limitations
9. Future research directions

Synthesizes side-by-side comparative matrices, common methodological approaches,
divergent trade-offs, and supported research gaps with verifiable page-level citations.
"""

from typing import Any, Dict, List, Optional
import re
import pandas as pd

from src.retriever import Retriever, get_retriever, RetrievalError
from src.llm_service import LLMService, LLMError, APIKeyMissingError
from src.summarizer import PaperSummarizer, CANONICAL_DIMENSIONS
from utils.citations import (
    build_rag_context,
    collect_broad_paper_chunks,
    extract_citations,
    format_citations_markdown,
)


# -----------------------------------------------------------------------------
# Custom Exceptions
# -----------------------------------------------------------------------------
class ComparisonError(Exception):
    """Base exception for multi-paper comparison failures."""
    pass


class InsufficientPapersError(ComparisonError):
    """Raised when fewer than 2 distinct papers are provided for comparison."""
    pass


class PaperNotFoundError(ComparisonError):
    """Raised when a specified document ID is not found in the vector store."""
    pass


# -----------------------------------------------------------------------------
# 9 Canonical Comparative Dimensions
# -----------------------------------------------------------------------------
COMPARATIVE_DIMENSIONS: List[str] = [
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

# Targeted retrieval queries per comparative dimension
DIMENSION_QUERIES: Dict[str, str] = {
    "Research Problem and Objectives": "primary research problem, motivation, limitations of prior work, and principal objectives",
    "Proposed Methodologies": "overall proposed methodology, theoretical framework, architecture, and conceptual workflow",
    "Models and Algorithms": "specific models, neural network architectures, mathematical equations, loss functions, attention layers, and algorithmic mechanisms",
    "Datasets": "datasets, corpora, data splits, tokenizers, vocabulary size, and preprocessing steps used in evaluation",
    "Experimental Setup": "experimental setup, training configuration, hardware, hyperparameters, optimizer, and baseline models compared",
    "Performance Metrics and Results": "quantitative evaluation metrics, BLEU, accuracy, latency, perplexity, and empirical benchmark performance results",
    "Key Contributions": "core novelties, primary scientific contributions, and key takeaways established by the authors",
    "Limitations": "explicit limitations, memory complexity, computational bottlenecks, constraints, and failure modes acknowledged",
    "Future Research Directions": "suggested future work, extensions to other modalities, open questions, and next research steps",
}


# -----------------------------------------------------------------------------
# System Grounding Prompt for Comparative Analysis
# -----------------------------------------------------------------------------
COMPARATOR_SYSTEM_PROMPT = """You are an elite scientific peer reviewer and comparative literature analyst.
Your objective is to produce rigorous, objective, and evidence-grounded comparative evaluations of multiple research papers.

STRICT GROUNDING & CITATION DIRECTIVES:
1. Base all comparisons EXCLUSIVELY on the provided context passages from each respective paper.
2. Mandatory In-Text Citations: Cite using standard square brackets specifying the exact source paper title and page number, e.g., [Attention Is All You Need, Page 3]. Never output internal passage references (like "Passage 3") or 【】 brackets.
3. Zero Fabrication Policy: Never invent datasets, metrics, formulas, author opinions, or limitations not explicitly stated in the context passages.
4. Distinguish Current Features from Future Work: Carefully check tense ("will be implemented", "next work", "future effort"). Never classify planned future work as an already-implemented system feature or current contribution; place planned extensions strictly under "Future Research Directions".
5. Handling Missing Information: Only write "Not explicitly stated in the paper." if the paper's retrieved passages genuinely lack details on that dimension. Examine experimental testbeds, devices, delays, constraints, and concluding next-work remarks before marking a field missing.
6. Analytical Rigor: Contrast mathematical mechanisms, architectural trade-offs, and empirical findings with high academic precision."""


# -----------------------------------------------------------------------------
# Multi-Paper Comparator Class
# -----------------------------------------------------------------------------
class PaperComparator:
    """
    Coordinates side-by-side comparative analysis of two or more research papers.
    Generates a structured comparison matrix, common approaches, methodological differences,
    and supported research gaps with verifiable page-level citations.
    """

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_service: Optional[LLMService] = None,
        summarizer: Optional[PaperSummarizer] = None,
        system_prompt: str = COMPARATOR_SYSTEM_PROMPT,
    ):
        """
        Initialize the Paper Comparator.

        Args:
            retriever (Optional[Retriever]): Instance of semantic retriever.
            llm_service (Optional[LLMService]): Instance of LLM client service.
            summarizer (Optional[PaperSummarizer]): Instance of paper summarizer.
            system_prompt (str): Grounding prompt for comparative synthesis.
        """
        self.retriever = retriever or get_retriever()
        self.llm_service = llm_service or LLMService()
        self.summarizer = summarizer or PaperSummarizer(
            retriever=self.retriever, llm_service=self.llm_service
        )
        self.system_prompt = system_prompt

    def _get_indexed_paper_titles(self) -> Dict[str, str]:
        """Fetch mapping of document_id -> paper_title from ChromaDB."""
        try:
            stats = self.retriever.vector_store.get_collection_stats()
            return {
                doc["document_id"]: doc.get("paper_title", "Research Paper")
                for doc in stats.get("documents", [])
            }
        except Exception:
            return {}

    def compare_papers(
        self,
        document_ids: List[str],
        dimensions: Optional[List[str]] = None,
        paper_titles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute multi-paper comparative analysis across selected dimensions.

        Steps:
        1. Validate at least 2 distinct papers are provided.
        2. Resolve paper titles and check presence in database.
        3. Retrieve grounded context passages for each paper across the dimensions.
        4. Synthesize comparative analysis via LLM:
           - Structured side-by-side comparison matrix.
           - Common approaches & shared patterns.
           - Methodological differences & trade-offs.
           - Research gaps supported by the selected literature.
        5. Extract deduplicated citations for each paper with page numbers.
        6. Construct a Pandas DataFrame and downloadable Markdown report.

        Args:
            document_ids (List[str]): List of 2 or more document IDs to compare.
            dimensions (Optional[List[str]]): Specific subset of dimensions to compare.
                Defaults to all 9 comparative dimensions.
            paper_titles (Optional[Dict[str, str]]): Optional explicit mapping of doc_id -> title.

        Returns:
            Dict[str, Any]: Complete comparative analysis dictionary.

        Raises:
            InsufficientPapersError: If fewer than 2 unique paper IDs are supplied.
            PaperNotFoundError: If any supplied paper ID is missing from the database.
            APIKeyMissingError: If LLM API key is not configured.
            ComparisonError: If comparative synthesis fails.
        """
        # 1. Validate inputs
        unique_ids = list(dict.fromkeys(document_ids))
        if len(unique_ids) < 2:
            raise InsufficientPapersError(
                f"At least 2 distinct research papers are required for comparison. Received: {len(unique_ids)}."
            )

        # 2. Resolve paper titles
        indexed_titles = self._get_indexed_paper_titles()
        resolved_titles: Dict[str, str] = {}
        for doc_id in unique_ids:
            if paper_titles and doc_id in paper_titles:
                resolved_titles[doc_id] = paper_titles[doc_id]
            elif doc_id in indexed_titles:
                resolved_titles[doc_id] = indexed_titles[doc_id]
            else:
                # If not found in indexed stats, verify if chunks exist
                chunks = self.retriever.retrieve(query="paper overview", top_k=1, document_id=doc_id)
                if chunks:
                    resolved_titles[doc_id] = chunks[0].get("paper_title", f"Paper ({doc_id})")
                else:
                    raise PaperNotFoundError(
                        f"Research paper with Document ID '{doc_id}' was not found in the vector database."
                    )

        target_dimensions = dimensions or COMPARATIVE_DIMENSIONS

        # 3. Retrieve context passages per paper
        per_paper_context: Dict[str, Dict[str, Any]] = {}
        all_retrieved_chunks: List[Dict[str, Any]] = []

        per_paper_budget = max(3, min(5, 10 // len(unique_ids)))
        for doc_id in unique_ids:
            title = resolved_titles[doc_id]
            dim_queries = [f"{dim}: {DIMENSION_QUERIES.get(dim, dim)}" for dim in target_dimensions]
            paper_chunks = collect_broad_paper_chunks(
                retriever=self.retriever,
                document_id=doc_id,
                queries=dim_queries,
                per_query_k=2,
                max_chunks=per_paper_budget,
            )

            if not paper_chunks:
                # Fallback to general retrieval for this paper
                paper_chunks = self.retriever.retrieve(query=title, top_k=6, document_id=doc_id)

            per_paper_context[doc_id] = {
                "title": title,
                "chunks": paper_chunks,
                "context_block": build_rag_context(paper_chunks),
            }
            all_retrieved_chunks.extend(paper_chunks)

        # 4. Construct Comparative Prompt
        prompt = self._build_comparison_prompt(unique_ids, resolved_titles, per_paper_context, target_dimensions)

        # 5. Invoke LLM for comparative synthesis
        response_text = self.llm_service.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
        )

        # 6. Parse structured response
        parsed = self._parse_comparison_response(response_text, unique_ids, resolved_titles, target_dimensions)

        # 7. Build DataFrame representation of the matrix
        matrix_df = self._build_matrix_dataframe(parsed["matrix"], resolved_titles, target_dimensions)

        # 8. Extract citations
        citations = extract_citations(all_retrieved_chunks)
        citations_md = format_citations_markdown(citations)

        # 9. Build downloadable Markdown report
        markdown_report = self._build_markdown_report(
            resolved_titles=resolved_titles,
            matrix_df=matrix_df,
            common_approaches=parsed["common_approaches"],
            methodological_differences=parsed["methodological_differences"],
            research_gaps=parsed["research_gaps"],
            citations_markdown=citations_md,
            provider=self.llm_service.provider,
            model=self.llm_service.model,
        )

        return {
            "document_ids": unique_ids,
            "paper_titles": resolved_titles,
            "dimensions": target_dimensions,
            "matrix": parsed["matrix"],
            "dataframe": matrix_df,
            "common_approaches": parsed["common_approaches"],
            "methodological_differences": parsed["methodological_differences"],
            "research_gaps": parsed["research_gaps"],
            "raw_response": response_text,
            "citations": citations,
            "citations_markdown": citations_md,
            "markdown_report": markdown_report,
            "markdown_export": markdown_report,
            "provider": self.llm_service.provider,
            "model": self.llm_service.model,
        }

    def _build_comparison_prompt(
        self,
        document_ids: List[str],
        resolved_titles: Dict[str, str],
        per_paper_context: Dict[str, Dict[str, Any]],
        dimensions: List[str],
    ) -> str:
        """Construct the grounded prompt for cross-paper comparative analysis."""
        context_sections = []
        for doc_id in document_ids:
            title = resolved_titles[doc_id]
            c_block = per_paper_context[doc_id]["context_block"]
            context_sections.append(
                f"=== RESEARCH PAPER: '{title}' (ID: {doc_id}) ===\n{c_block}\n"
            )

        full_context = "\n".join(context_sections)

        dims_list = "\n".join(f"- {d}" for d in dimensions)
        paper_names = ", ".join(f"'{resolved_titles[d]}'" for d in document_ids)

        prompt = (
            f"You are comparing the following research papers: {paper_names}.\n\n"
            f"Context Passages from Selected Papers:\n{full_context}\n\n"
            f"TASK:\n"
            f"Perform a comprehensive comparative evaluation across these dimensions:\n{dims_list}\n\n"
            f"Format your response EXACTLY with the following structure:\n\n"
            f"### Comparison Matrix\n"
            f"For each dimension listed above, output a section:\n"
            f"#### <Dimension Title>\n"
        )

        for doc_id in document_ids:
            title = resolved_titles[doc_id]
            prompt += (
                f"- **{title}**: [Concise, factual summary for this paper with exact page citations e.g. [{title}, Page X]. "
                f"Always write the FULL paper title on every bullet—do NOT abbreviate with '...'. "
                f"If not mentioned, write 'Not explicitly stated in the paper.']\n"
            )

        prompt += (
            f"\n### Common Approaches\n"
            f"[Identify shared theoretical foundations, architectural mechanisms, or evaluation practices across the papers, with page citations]\n\n"
            f"### Methodological Differences\n"
            f"[Highlight significant architectural divergences, trade-offs, and operational contrasts between the papers, with page citations]\n\n"
            f"### Research Gaps\n"
            f"[Identify open research gaps, unresolved challenges, or unaddressed questions emerging from the joint analysis of these papers]\n\n"
            f"Strict Grounding: Never fabricate details or assume unstated information. Every claim must have an in-text citation."
        )

        return prompt

    def _parse_comparison_response(
        self,
        raw_text: str,
        document_ids: List[str],
        resolved_titles: Dict[str, str],
        dimensions: List[str],
    ) -> Dict[str, Any]:
        """Parse structured response into matrix entries, commonalities, differences, and gaps."""
        matrix: Dict[str, Dict[str, str]] = {d: {} for d in dimensions}

        # 1. Parse Comparison Matrix
        for dim in dimensions:
            dim_pattern = rf"#{{2,4}}\s*(?:\d+\.\s*)?{re.escape(dim)}[:\s]*\n(.*?)(?=\n#{{2,4}}\s|\Z)"
            dim_match = re.search(dim_pattern, raw_text, re.DOTALL | re.IGNORECASE)

            dim_block = dim_match.group(1).strip() if dim_match else ""

            # Pre-extract ordered bullet entries for fallback matching (e.g. if LLM shortened title with '…')
            ordered_bullets = re.findall(
                r"(?:^|\n)[-*•]\s*\*\*([^\*\n]+?)\*\*\s*:\s*(.*?)(?=\n[-*•]\s*\*\*|\n#{2,4}|\Z)",
                dim_block,
                re.DOTALL,
            )

            for idx, doc_id in enumerate(document_ids):
                title = resolved_titles[doc_id]
                base_title = title[:-4] if title.lower().endswith(".pdf") else title
                title_variants = [re.escape(title)]
                if base_title != title:
                    title_variants.append(re.escape(base_title))
                title_alt = "|".join(title_variants)

                entry_pattern = (
                    rf"(?:^|\n)[-*•]\s*(?:\*\*|`)?(?:{title_alt})(?:\*\*|`)?\s*:\s*(.*?)"
                    rf"(?=\n[-*•]\s*(?:\*\*|`)?|\n#{{2,4}}|\Z)"
                )
                entry_match = re.search(entry_pattern, dim_block, re.DOTALL | re.IGNORECASE)

                if entry_match:
                    matrix[dim][title] = entry_match.group(1).strip()
                else:
                    # Try normalized prefix match (handles abbreviated titles like 'Real-Time…' or 'Supply-Chain…')
                    norm_title = re.sub(r"[-_\s]+", "", base_title.lower())
                    prefix_matched = None
                    for b_label, b_body in ordered_bullets:
                        norm_label = re.sub(r"[-_\s…\.]+", "", b_label.lower())
                        if norm_label and (norm_title.startswith(norm_label[:8]) or norm_label.startswith(norm_title[:8])):
                            prefix_matched = b_body.strip()
                            break

                    if prefix_matched:
                        matrix[dim][title] = prefix_matched
                    elif len(ordered_bullets) == len(document_ids):
                        matrix[dim][title] = ordered_bullets[idx][1].strip()
                    else:
                        # Looser fallback pattern
                        loose_pattern = rf"(?:{title_alt})[:\s\n*`]+(.*?)(?=\n[-*•]|\n#{{2,4}}|\Z)"
                        loose_match = re.search(loose_pattern, dim_block, re.DOTALL | re.IGNORECASE)
                        if loose_match:
                            matrix[dim][title] = loose_match.group(1).strip()
                        else:
                            matrix[dim][title] = "Not explicitly stated in the paper."

        # 2. Parse Common Approaches
        common_match = re.search(
            r"###\s*Common Approaches\s*\n(.*?)(?=\n###|\Z)",
            raw_text,
            re.DOTALL | re.IGNORECASE,
        )
        common_approaches = (
            common_match.group(1).strip()
            if common_match
            else "The selected papers do not share explicitly stated common approaches."
        )

        # 3. Parse Methodological Differences
        diff_match = re.search(
            r"###\s*Methodological Differences\s*\n(.*?)(?=\n###|\Z)",
            raw_text,
            re.DOTALL | re.IGNORECASE,
        )
        methodological_differences = (
            diff_match.group(1).strip()
            if diff_match
            else "No explicit methodological differences identified in retrieved passages."
        )

        # 4. Parse Research Gaps
        gaps_match = re.search(
            r"###\s*Research Gaps\s*\n(.*?)(?=\n###|\Z)",
            raw_text,
            re.DOTALL | re.IGNORECASE,
        )
        research_gaps = (
            gaps_match.group(1).strip()
            if gaps_match
            else "No explicit research gaps highlighted in the retrieved passages."
        )

        return {
            "matrix": matrix,
            "common_approaches": common_approaches,
            "methodological_differences": methodological_differences,
            "research_gaps": research_gaps,
        }

    def _build_matrix_dataframe(
        self,
        matrix: Dict[str, Dict[str, str]],
        resolved_titles: Dict[str, str],
        dimensions: List[str],
    ) -> pd.DataFrame:
        """Convert comparative matrix dictionary into a structured Pandas DataFrame."""
        columns = list(resolved_titles.values())
        data: Dict[str, List[str]] = {col: [] for col in columns}

        for dim in dimensions:
            dim_row = matrix.get(dim, {})
            for col in columns:
                data[col].append(dim_row.get(col, "Not explicitly stated in the paper."))

        df = pd.DataFrame(data, index=dimensions)
        df.index.name = "Comparative Dimension"
        return df

    def _build_markdown_report(
        self,
        resolved_titles: Dict[str, str],
        matrix_df: pd.DataFrame,
        common_approaches: str,
        methodological_differences: str,
        research_gaps: str,
        citations_markdown: str,
        provider: str,
        model: str,
    ) -> str:
        """Generate a complete, publishable Markdown report for download and export."""
        paper_names = " vs ".join(resolved_titles.values())
        lines = [
            f"# Multi-Paper Comparative Matrix: {paper_names}",
            f"**Evaluation Engine:** AI Research Paper Intelligence Platform ({provider}/{model})",
            f"**Compared Papers:** {', '.join(f'`{t}`' for t in resolved_titles.values())}",
            "",
            "## 1. Side-by-Side Comparison Matrix",
            "",
        ]

        # Convert DataFrame to Markdown table
        try:
            lines.append(matrix_df.to_markdown())
        except Exception:
            lines.append(matrix_df.to_string())
        lines.extend(
            [
                "",
                "## 2. Common Methodological Approaches",
                common_approaches,
                "",
                "## 3. Methodological Differences & Trade-Offs",
                methodological_differences,
                "",
                "## 4. Supported Research Gaps & Open Challenges",
                research_gaps,
                "",
                "## 5. Verified Source Citations",
                citations_markdown,
                "",
            ]
        )
        return "\n".join(lines)
