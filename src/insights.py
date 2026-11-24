"""
Cross-Paper Research Insights & Trends Engine.

Analyzes multiple indexed scientific research papers to discover:
1. Cross-paper trends: algorithms, methodologies, datasets, evaluation metrics, and emerging paradigms.
2. Recurring research problems and contrasting author solutions.
3. Common limitations repeatedly acknowledged across papers with page-level citations.
4. Chronological research evolution (when publication-year metadata is available).
5. Future research opportunities: strictly distinguishing author-stated future directions
   from AI-inferred opportunities.
6. Rigorous citation verification and zero-fabrication safeguards.
"""

from typing import Any, Dict, List, Optional
import re

from src.retriever import Retriever, get_retriever, RetrievalError
from src.llm_service import LLMService, LLMError, APIKeyMissingError
from utils.citations import extract_citations, format_citations_markdown, build_rag_context


# -----------------------------------------------------------------------------
# Custom Exceptions
# -----------------------------------------------------------------------------
class InsightsError(Exception):
    """Base exception for research insights failures."""
    pass


class InsufficientPapersError(InsightsError):
    """Raised when fewer than 2 distinct papers are provided for cross-paper analysis."""
    pass


class PaperNotFoundError(InsightsError):
    """Raised when a requested document ID does not exist in the database."""
    pass


# -----------------------------------------------------------------------------
# System Grounding Prompt for Research Insights Engine
# -----------------------------------------------------------------------------
INSIGHTS_SYSTEM_PROMPT = """You are an expert scientific meta-analyst, research director, and literature review specialist.
Your objective is to perform a rigorous, evidence-grounded cross-paper analysis of multiple research papers to identify trends, recurring problems, common limitations, research evolution, and future opportunities.

STRICT GROUNDING & METHODOLOGICAL DIRECTIVES:
1. Strict Grounding: Base all insights, trends, and limitations EXCLUSIVELY on the provided context passages from each respective paper.
2. Mandatory In-Text Citations: Every single factual claim, algorithm mention, dataset, metric, or limitation MUST cite the source paper title and page number e.g. [Attention Is All You Need, Page 3].
3. Zero Fabrication Policy: Never invent statistics, benchmark scores, publication years, or limitations not explicitly stated in the context passages.
4. Missing Information Handling: If a trend or detail is not present in the passages, write "Not explicitly stated in the retrieved passages." Never assume or speculate.
5. Distinction of Future Directions:
   - "Author-Stated Future Directions": MUST cite explicit author statements with page numbers e.g. [Attention Is All You Need, Page 10].
   - "AI-Inferred Research Opportunities": MUST be explicitly labeled as AI-inferred syntheses derived from recurring limitations, trade-offs, and gaps.
6. Research Evolution Rules:
   - When publication-year metadata is provided, analyze chronological shifts across years.
   - When publication years are missing or insufficient, state explicitly: "Chronological research evolution cannot be established because publication-year metadata is unavailable or insufficient for the selected papers." Do NOT infer temporal trends.
7. Corpus Scope Acknowledgment: Explicitly treat the findings as characteristic of the selected paper collection rather than the entire global scientific discipline."""


# -----------------------------------------------------------------------------
# Core Research Insights Engine
# -----------------------------------------------------------------------------
class ResearchInsightsEngine:
    """
    Coordinates cross-paper literature synthesis across multiple indexed research papers.
    """

    CORE_TOPIC_QUERIES: Dict[str, str] = {
        "algorithms_models": "algorithms, neural network architectures, attention mechanisms, loss functions, models used",
        "methodologies": "proposed methodology, theoretical framework, system workflow, supervised unsupervised pretraining",
        "datasets": "benchmark datasets, corpora, tokenization, dataset size, training corpus, splits",
        "metrics": "evaluation metrics, BLEU, accuracy, F1 score, perplexity, latency, empirical results",
        "problems": "primary research problem, motivation, limitations of prior work, research challenge",
        "limitations": "limitations, constraints, assumptions, computational overhead, memory bottleneck, failure cases",
        "future_work": "future work, next steps, open research directions, prospective extensions suggested by authors",
    }

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_service: Optional[LLMService] = None,
        system_prompt: str = INSIGHTS_SYSTEM_PROMPT,
    ):
        """
        Initialize the Research Insights Engine.

        Args:
            retriever (Optional[Retriever]): Instance of semantic retriever.
            llm_service (Optional[LLMService]): Instance of LLM client service.
            system_prompt (str): Grounding system prompt for meta-analysis.
        """
        self.retriever = retriever or get_retriever()
        self.llm_service = llm_service or LLMService()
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

    def detect_publication_year(self, text: str, title: str = "") -> Optional[int]:
        """
        Attempt to heuristically extract publication year from paper title or text.
        Returns None if no credible 4-digit year (1950-2030) is found.
        """
        # 1. Search in title first (e.g., "Paper Title (2018)" or "2017 Paper")
        title_match = re.search(r"\b(19\d\d|20[0-3]\d)\b", title)
        if title_match:
            return int(title_match.group(1))

        # 2. Search for arXiv identifiers e.g. arXiv:1706.03762 -> 2017
        arxiv_match = re.search(r"arxiv:\s*([0-2]\d)([0-1]\d)\.", text, re.IGNORECASE)
        if arxiv_match:
            yy = int(arxiv_match.group(1))
            year = 2000 + yy if yy < 50 else 1900 + yy
            if 1950 <= year <= 2030:
                return year

        # 3. Look for explicit conference / year headers e.g. "NeurIPS 2017", "ICLR 2019"
        conf_match = re.search(r"\b(neurips|iclr|icml|acl|emnlp|cvpr|naacl|aaai)\s*(19\d\d|20[0-3]\d)\b", text, re.IGNORECASE)
        if conf_match:
            return int(conf_match.group(2))

        return None

    def generate_insights(
        self,
        document_ids: List[str],
        publication_years: Optional[Dict[str, Optional[int]]] = None,
        paper_titles: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute comprehensive cross-paper insights and trend discovery across selected papers.

        Args:
            document_ids (List[str]): List of 2 or more document IDs to analyze.
            publication_years (Optional[Dict[str, Optional[int]]]): Optional mapping of doc_id -> publication year.
            paper_titles (Optional[Dict[str, str]]): Optional explicit mapping of doc_id -> title.

        Returns:
            Dict[str, Any]: Structured insights response object.

        Raises:
            InsufficientPapersError: If fewer than 2 distinct papers are provided.
            PaperNotFoundError: If any document ID does not exist in the database.
            APIKeyMissingError: If active LLM API key is not configured.
            InsightsError: If insights synthesis fails.
        """
        # 1. Validation
        unique_ids = list(dict.fromkeys(document_ids))
        if len(unique_ids) < 2:
            raise InsufficientPapersError(
                f"At least 2 distinct research papers are required for cross-paper insights. Received: {len(unique_ids)}."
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
                chunks = self.retriever.retrieve(query="overview", top_k=1, document_id=doc_id)
                if chunks:
                    resolved_titles[doc_id] = chunks[0].get("paper_title", f"Paper ({doc_id})")
                else:
                    raise PaperNotFoundError(
                        f"Research paper with Document ID '{doc_id}' was not found in the vector database."
                    )

        # 3. Retrieve relevant context passages across topics for each paper
        per_paper_data: Dict[str, Dict[str, Any]] = {}
        all_retrieved_chunks: List[Dict[str, Any]] = []

        for doc_id in unique_ids:
            title = resolved_titles[doc_id]
            paper_chunks: List[Dict[str, Any]] = []
            seen_cids = set()

            for topic, query_str in self.CORE_TOPIC_QUERIES.items():
                sub_chunks = self.retriever.retrieve(
                    query=query_str,
                    top_k=2,
                    document_id=doc_id,
                )
                for c in sub_chunks:
                    cid = c.get("chunk_id")
                    if cid and cid not in seen_cids:
                        seen_cids.add(cid)
                        paper_chunks.append(c)

            if not paper_chunks:
                # Fallback broad retrieval
                paper_chunks = self.retriever.retrieve(query=title, top_k=6, document_id=doc_id)

            concatenated_text = " ".join(c.get("text", "") for c in paper_chunks)

            # Resolve publication year
            year = None
            if publication_years and doc_id in publication_years and publication_years[doc_id]:
                year = int(publication_years[doc_id])
            else:
                year = self.detect_publication_year(concatenated_text, title)

            per_paper_data[doc_id] = {
                "title": title,
                "year": year,
                "chunks": paper_chunks,
                "context_block": build_rag_context(paper_chunks),
            }
            all_retrieved_chunks.extend(paper_chunks)

        # Check chronological feasibility
        resolved_years = {d: per_paper_data[d]["year"] for d in unique_ids}
        valid_years = [y for y in resolved_years.values() if y is not None]
        has_chronological_data = len(valid_years) >= 2 and len(set(valid_years)) >= 2

        # 4. Construct Structured Prompt
        prompt = self._build_insights_prompt(
            document_ids=unique_ids,
            resolved_titles=resolved_titles,
            resolved_years=resolved_years,
            has_chronological_data=has_chronological_data,
            per_paper_data=per_paper_data,
        )

        # 5. Invoke LLM for synthesis
        response_text = self.llm_service.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
        )

        # 6. Parse structured response
        parsed = self._parse_insights_response(response_text, has_chronological_data)

        # 7. Extract deduplicated citations
        citations = extract_citations(all_retrieved_chunks)
        citations_md = format_citations_markdown(citations)

        # 8. Build downloadable Markdown report
        markdown_report = self._build_markdown_report(
            resolved_titles=resolved_titles,
            resolved_years=resolved_years,
            has_chronological_data=has_chronological_data,
            parsed=parsed,
            citations_markdown=citations_md,
            provider=self.llm_service.provider,
            model=self.llm_service.model,
        )

        return {
            "document_ids": unique_ids,
            "paper_titles": resolved_titles,
            "publication_years": resolved_years,
            "has_chronological_data": has_chronological_data,
            "trends": parsed["trends"],
            "recurring_problems": parsed["recurring_problems"],
            "common_limitations": parsed["common_limitations"],
            "research_evolution": parsed["research_evolution"],
            "future_opportunities": parsed["future_opportunities"],
            "citations": citations,
            "citations_markdown": citations_md,
            "markdown_report": markdown_report,
            "raw_response": response_text,
            "provider": self.llm_service.provider,
            "model": self.llm_service.model,
        }

    def _build_insights_prompt(
        self,
        document_ids: List[str],
        resolved_titles: Dict[str, str],
        resolved_years: Dict[str, Optional[int]],
        has_chronological_data: bool,
        per_paper_data: Dict[str, Dict[str, Any]],
    ) -> str:
        """Construct the prompt guiding the LLM through the 5 insights dimensions."""
        sections = []
        for doc_id in document_ids:
            title = resolved_titles[doc_id]
            year_str = f" (Year: {resolved_years[doc_id]})" if resolved_years.get(doc_id) else " (Year: Unknown)"
            c_block = per_paper_data[doc_id]["context_block"]
            sections.append(f"=== PAPER: '{title}'{year_str} (ID: {doc_id}) ===\n{c_block}\n")

        full_context = "\n".join(sections)
        paper_list = ", ".join(f"'{resolved_titles[d]}'" for d in document_ids)

        prompt = (
            f"You are conducting a cross-paper research intelligence meta-analysis on the following papers: {paper_list}.\n\n"
            f"Context Passages from Selected Papers:\n{full_context}\n\n"
            f"TASK:\n"
            f"Synthesize research patterns across the selected papers. Format your response EXACTLY with the following headers:\n\n"
            f"### 1. Research Trends\n"
            f"#### Frequently Used Algorithms and Models\n"
            f"[Detail recurrent algorithms, attention, loss functions, and architectures with citations e.g. [Title, Page X]]\n\n"
            f"#### Common Methodologies and Frameworks\n"
            f"[Detail recurring methodologies, paradigms, pre-training objectives, or workflows with citations]\n\n"
            f"#### Frequently Used Datasets and Corpora\n"
            f"[List benchmark datasets, corpora, tokenization sizes, and data preprocessing steps with citations]\n\n"
            f"#### Common Evaluation Metrics\n"
            f"[List evaluation metrics, BLEU, accuracy, F1, perplexity, and baseline setups with citations]\n\n"
            f"#### Emerging Approaches\n"
            f"[Highlight novel or emergent conceptual approaches introduced in the selected collection with citations]\n\n"
            f"### 2. Recurring Research Problems\n"
            f"[Identify research problems and bottlenecks shared across multiple papers and contrast how different authors approach them with citations]\n\n"
            f"### 3. Common Limitations\n"
            f"[Detail limitations and computational/memory constraints repeatedly acknowledged across the papers with citations]\n\n"
            f"### 4. Research Evolution\n"
        )

        if has_chronological_data:
            chronological_order = sorted(document_ids, key=lambda d: resolved_years.get(d) or 0)
            chrono_str = " -> ".join(f"{resolved_titles[d]} ({resolved_years[d]})" for d in chronological_order)
            prompt += (
                f"[Chronological order: {chrono_str}. Analyze shifts in algorithms, methodologies, model scale, "
                f"and research focus across publication years with citations.]\n\n"
            )
        else:
            prompt += (
                f"Chronological research evolution cannot be established because publication-year metadata "
                f"is unavailable or insufficient for the selected papers. Temporal progression has not been inferred to maintain empirical fidelity.\n\n"
            )

        prompt += (
            f"### 5. Future Research Opportunities\n"
            f"#### Author-Stated Future Directions\n"
            f"[Strictly cite explicit future directions and extensions stated directly by the authors with citations e.g. [Title, Page X]]\n\n"
            f"#### AI-Inferred Research Opportunities\n"
            f"[Synthesize novel research opportunities and unaddressed intersections derived from recurring limitations, trade-offs, and gaps. "
            f"Clearly label these as AI-inferred analytical opportunities.]\n\n"
            f"### 6. Scope Note\n"
            f"Note: These insights and trends are derived exclusively from the selected subset of {len(document_ids)} papers and reflect "
            f"patterns within this specific collection rather than an exhaustive survey of the global discipline.\n\n"
            f"Strict Grounding: Never fabricate details or assume unstated information. Every claim must have an in-text citation."
        )

        return prompt

    def _parse_insights_response(
        self,
        raw_text: str,
        has_chronological_data: bool,
    ) -> Dict[str, Any]:
        """Parse structured LLM output into discrete insights sections."""
        # Helper to extract blocks by header
        def extract_section(start_header: str, next_headers: List[str]) -> str:
            pattern = rf"{re.escape(start_header)}\s*\n(.*?)(?=\n###|\Z)"
            match = re.search(pattern, raw_text, re.DOTALL | re.IGNORECASE)
            return match.group(1).strip() if match else "Not explicitly discussed in the retrieved passages."

        # 1. Trends sub-dimensions
        def extract_sub_trend(sub_title: str) -> str:
            pattern = rf"####\s*{re.escape(sub_title)}\s*\n(.*?)(?=\n####|\n###|\Z)"
            match = re.search(pattern, raw_text, re.DOTALL | re.IGNORECASE)
            return match.group(1).strip() if match else "Not explicitly stated in the retrieved passages."

        trends = {
            "algorithms_and_models": extract_sub_trend("Frequently Used Algorithms and Models"),
            "methodologies": extract_sub_trend("Common Methodologies and Frameworks"),
            "datasets": extract_sub_trend("Frequently Used Datasets and Corpora"),
            "evaluation_metrics": extract_sub_trend("Common Evaluation Metrics"),
            "emerging_approaches": extract_sub_trend("Emerging Approaches"),
        }

        # 2. Recurring Research Problems
        recurring_problems = extract_section("### 2. Recurring Research Problems", ["### 3. Common Limitations"])

        # 3. Common Limitations
        common_limitations = extract_section("### 3. Common Limitations", ["### 4. Research Evolution"])

        # 4. Research Evolution
        evolution_text = extract_section("### 4. Research Evolution", ["### 5. Future Research Opportunities"])
        research_evolution = {
            "available": has_chronological_data,
            "content": evolution_text,
        }

        # 5. Future Research Opportunities (Author-Stated vs AI-Inferred)
        author_future_match = re.search(
            r"####\s*Author-Stated Future Directions\s*\n(.*?)(?=\n####|\n###|\Z)",
            raw_text,
            re.DOTALL | re.IGNORECASE,
        )
        author_stated = (
            author_future_match.group(1).strip()
            if author_future_match
            else "Not explicitly stated in the retrieved passages."
        )

        inferred_future_match = re.search(
            r"####\s*AI-Inferred Research Opportunities\s*\n(.*?)(?=\n####|\n###|\Z)",
            raw_text,
            re.DOTALL | re.IGNORECASE,
        )
        ai_inferred = (
            inferred_future_match.group(1).strip()
            if inferred_future_match
            else "No specific AI-inferred research opportunities synthesized from the retrieved text."
        )

        future_opportunities = {
            "author_stated_directions": author_stated,
            "ai_inferred_opportunities": ai_inferred,
        }

        return {
            "trends": trends,
            "recurring_problems": recurring_problems,
            "common_limitations": common_limitations,
            "research_evolution": research_evolution,
            "future_opportunities": future_opportunities,
        }

    def _build_markdown_report(
        self,
        resolved_titles: Dict[str, str],
        resolved_years: Dict[str, Optional[int]],
        has_chronological_data: bool,
        parsed: Dict[str, Any],
        citations_markdown: str,
        provider: str,
        model: str,
    ) -> str:
        """Construct a complete, publishable Markdown report for download and export."""
        paper_names = ", ".join(f"`{t}`" for t in resolved_titles.values())
        lines = [
            "# Cross-Paper Research Insights & Trends Report",
            f"**Synthesis Engine:** AI Research Paper Intelligence Platform ({provider}/{model})",
            f"**Analyzed Papers:** {paper_names}",
            "",
            "> **Scope Disclaimer:** These insights and trends are derived exclusively from the selected subset "
            f"of {len(resolved_titles)} paper(s) and reflect patterns within this specific collection rather than "
            "an exhaustive survey of the global discipline.",
            "",
            "## 1. Cross-Paper Research Trends",
            "### Frequently Used Algorithms and Models",
            parsed["trends"]["algorithms_and_models"],
            "",
            "### Common Methodologies and Frameworks",
            parsed["trends"]["methodologies"],
            "",
            "### Frequently Used Datasets and Corpora",
            parsed["trends"]["datasets"],
            "",
            "### Common Evaluation Metrics",
            parsed["trends"]["evaluation_metrics"],
            "",
            "### Emerging Approaches",
            parsed["trends"]["emerging_approaches"],
            "",
            "## 2. Recurring Research Problems",
            parsed["recurring_problems"],
            "",
            "## 3. Common Limitations Across Selected Papers",
            parsed["common_limitations"],
            "",
            "## 4. Chronological Research Evolution",
            parsed["research_evolution"]["content"],
            "",
            "## 5. Future Research Opportunities",
            "### Author-Stated Future Directions",
            parsed["future_opportunities"]["author_stated_directions"],
            "",
            "### AI-Inferred Research Opportunities",
            parsed["future_opportunities"]["ai_inferred_opportunities"],
            "",
            "## 6. Verified Source Citations",
            citations_markdown,
            "",
        ]
        return "\n".join(lines)
