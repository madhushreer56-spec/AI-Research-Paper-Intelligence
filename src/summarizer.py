"""
Structured Research Paper Summarization Engine.

Implements multi-dimensional academic summarization across 8 canonical scientific dimensions:
1. Research Problem and Objective
2. Proposed Methodology
3. Models and Algorithms
4. Dataset Description
5. Experimental Setup and Results
6. Key Findings and Contributions
7. Limitations
8. Future Scope

Enforces strict academic grounding, verifiable in-text page citations, and zero fabrication.
"""

from typing import Any, Dict, List, Optional
import re

from src.retriever import Retriever, get_retriever, RetrievalError
from src.llm_service import LLMService, LLMError, APIKeyMissingError
from utils.citations import (
    build_rag_context,
    extract_citations,
    format_citations_markdown,
)


# -----------------------------------------------------------------------------
# Custom Exceptions
# -----------------------------------------------------------------------------
class SummarizationError(Exception):
    """Base exception for summarization failures."""
    pass


class PaperNotFoundError(SummarizationError):
    """Raised when the requested document ID is not found in the vector database."""
    pass


class DimensionNotFoundError(SummarizationError):
    """Raised when an unrecognized summarization dimension is requested."""
    pass


# -----------------------------------------------------------------------------
# Canonical 8 Academic Dimensions
# -----------------------------------------------------------------------------
CANONICAL_DIMENSIONS: Dict[str, Dict[str, str]] = {
    "problem_objective": {
        "title": "Research Problem and Objective",
        "query": "What is the primary research problem, motivation, limitations of prior work, and main objective addressed in this paper?",
        "focus": "core problem addressed, research gap, and principal goals of the authors",
    },
    "methodology": {
        "title": "Proposed Methodology",
        "query": "What is the overall proposed methodology, theoretical framework, architecture, and workflow introduced?",
        "focus": "conceptual methodology, architecture, and procedural framework",
    },
    "models_algorithms": {
        "title": "Models and Algorithms",
        "query": "What specific models, architectures, mathematical equations, loss functions, and algorithmic mechanisms are utilized?",
        "focus": "specific mathematical formulas, model components (e.g., attention layers, embeddings), and algorithmic operations",
    },
    "dataset": {
        "title": "Dataset Description",
        "query": "What datasets, corpora, data collection procedures, splits, tokenizers, or preprocessing steps are used in the experiments?",
        "focus": "benchmark datasets, training corpus size, and preprocessing pipelines",
    },
    "experiments_results": {
        "title": "Experimental Setup and Results",
        "query": "What is the experimental setup, training hyperparameters, baseline models compared, evaluation metrics, and empirical performance results?",
        "focus": "experimental configuration, evaluation metrics (e.g., BLEU, accuracy, perplexity), baseline comparisons, and quantitative results",
    },
    "contributions": {
        "title": "Key Findings and Contributions",
        "query": "What are the primary contributions, scientific novelties, and key conclusions established in this research?",
        "focus": "novel contributions to the scientific community and key empirical conclusions",
    },
    "limitations": {
        "title": "Limitations",
        "query": "What are the limitations, failure modes, computational overhead, memory constraints, or assumptions acknowledged by the authors?",
        "focus": "limitations, constraints, assumptions, and failure cases explicitly identified by the authors",
    },
    "future_scope": {
        "title": "Future Scope",
        "query": "What directions for future work, potential extensions, open questions, or broader applications are suggested?",
        "focus": "future research directions, extensions, and open problems highlighted in the paper",
    },
}

DIMENSION_TITLES: List[str] = [d["title"] for d in CANONICAL_DIMENSIONS.values()]


# -----------------------------------------------------------------------------
# System Grounding Prompt for Academic Summarization
# -----------------------------------------------------------------------------
SUMMARIZER_SYSTEM_PROMPT = """You are an expert scientific researcher and academic literature analyst.
Your objective is to generate rigorous, objective, and evidence-grounded summaries of research papers across canonical scientific dimensions.

STRICT GROUNDING & CITATION RULES:
1. Base all explanations EXCLUSIVELY on the provided context passages from the research paper.
2. In-text Citations: For every key factual claim, mention the source document title and page number (e.g., [Attention Is All You Need, Page 3]).
3. Zero Fabrication: Never invent datasets, metrics, formulas, author opinions, or limitations not explicitly stated in the context passages.
4. Handling Missing Information: If the provided passages do NOT explicitly describe the requested dimension (e.g., limitations or future scope are omitted or not in the retrieved passages), output:
   "Not explicitly stated in the retrieved passages of this paper."
   Do NOT guess, speculate, or extrapolate what typical limitations might be.
5. Formatting: Output clear, academic bullet points or concise paragraphs with high technical fidelity."""


# -----------------------------------------------------------------------------
# Structured Paper Summarizer Class
# -----------------------------------------------------------------------------
class PaperSummarizer:
    """
    Coordinates multi-dimensional academic summarization of research papers.
    Extracts an Executive Overall Summary and 8 canonical structured dimensions.
    """

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_service: Optional[LLMService] = None,
        system_prompt: str = SUMMARIZER_SYSTEM_PROMPT,
    ):
        """
        Initialize the Paper Summarizer.

        Args:
            retriever (Optional[Retriever]): Instance of semantic retriever.
            llm_service (Optional[LLMService]): Instance of LLM client service.
            system_prompt (str): System prompt enforcing strict academic grounding.
        """
        self.retriever = retriever or get_retriever()
        self.llm_service = llm_service or LLMService()
        self.system_prompt = system_prompt

    def _resolve_paper_title(self, document_id: str) -> str:
        """Helper to look up a document's title from ChromaDB stats or chunks."""
        try:
            stats = self.retriever.vector_store.get_collection_stats()
            for doc in stats.get("documents", []):
                if doc.get("document_id") == document_id:
                    return doc.get("paper_title", "Research Paper")
        except Exception:
            pass
        return "Research Paper"

    def summarize_dimension(
        self,
        document_id: str,
        dimension_key: str,
        top_k: int = 4,
        paper_title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate a grounded summary for a single canonical dimension.

        Args:
            document_id (str): Target research paper ID in ChromaDB.
            dimension_key (str): Key or title of the canonical dimension.
            top_k (int): Number of context chunks to retrieve. Default: 4.
            paper_title (Optional[str]): Human-readable paper title.

        Returns:
            Dict[str, Any]: Structured summary dictionary for this dimension.

        Raises:
            DimensionNotFoundError: If dimension_key is not recognized.
            PaperNotFoundError: If document_id has no chunks in database.
        """
        if not document_id or not document_id.strip():
            raise PaperNotFoundError("Document ID cannot be empty.")

        clean_doc_id = document_id.strip()

        # Resolve dimension configuration
        dim_cfg = None
        dim_key_clean = dimension_key.strip().lower()
        if dim_key_clean in CANONICAL_DIMENSIONS:
            dim_cfg = CANONICAL_DIMENSIONS[dim_key_clean]
        else:
            # Check by title
            for cfg in CANONICAL_DIMENSIONS.values():
                if cfg["title"].lower() == dim_key_clean:
                    dim_cfg = cfg
                    break

        if not dim_cfg:
            raise DimensionNotFoundError(
                f"Dimension '{dimension_key}' is not recognized. "
                f"Supported dimensions: {', '.join(DIMENSION_TITLES)}"
            )

        resolved_title = paper_title or self._resolve_paper_title(clean_doc_id)

        # Retrieve relevant passages for this dimension
        chunks = self.retriever.retrieve(
            query=dim_cfg["query"],
            top_k=top_k,
            document_id=clean_doc_id,
        )

        if not chunks:
            return {
                "dimension": dim_cfg["title"],
                "summary": "Not explicitly stated in the retrieved passages of this paper.",
                "has_context": False,
                "citations": [],
                "citations_markdown": "*No source citations found.*",
                "retrieved_chunks": [],
            }

        context_block = build_rag_context(chunks)
        user_prompt = (
            f"Context Passages from Research Paper '{resolved_title}':\n"
            f"{context_block}\n\n"
            f"Dimension: {dim_cfg['title']}\n"
            f"Instructions:\n"
            f"Synthesize the {dim_cfg['focus']} strictly based on the passages above. "
            f"Include exact page citations e.g. [{resolved_title}, Page X] for every fact. "
            f"If the information is missing or not explicitly stated in the passages, reply with: "
            f"'Not explicitly stated in the retrieved passages of this paper.'"
        )

        summary_text = self.llm_service.generate(
            prompt=user_prompt,
            system_prompt=self.system_prompt,
        )

        citations = extract_citations(chunks)
        citations_md = format_citations_markdown(citations)

        return {
            "dimension": dim_cfg["title"],
            "summary": summary_text,
            "has_context": True,
            "citations": citations,
            "citations_markdown": citations_md,
            "retrieved_chunks": chunks,
        }

    def generate_overall_summary(
        self,
        document_id: str,
        top_k: int = 6,
        paper_title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate an Executive Overall Summary synthesizing the paper's core hypothesis,
        methodology, and primary empirical findings.

        Args:
            document_id (str): Target research paper ID in ChromaDB.
            top_k (int): Number of context chunks to retrieve. Default: 6.
            paper_title (Optional[str]): Human-readable paper title.

        Returns:
            Dict[str, Any]: Dictionary containing overall summary text and citations.
        """
        if not document_id or not document_id.strip():
            raise PaperNotFoundError("Document ID cannot be empty.")

        clean_doc_id = document_id.strip()
        resolved_title = paper_title or self._resolve_paper_title(clean_doc_id)

        # Retrieve broad overview passages (Abstract, Introduction, Conclusions)
        overview_query = (
            "Abstract, introduction, proposed architecture, key methodology, "
            "and primary empirical results and conclusion of the paper."
        )
        chunks = self.retriever.retrieve(
            query=overview_query,
            top_k=top_k,
            document_id=clean_doc_id,
        )

        if not chunks:
            return {
                "overall_summary": "No supporting context passages found for this paper.",
                "has_context": False,
                "citations": [],
                "citations_markdown": "*No source citations found.*",
                "retrieved_chunks": [],
            }

        context_block = build_rag_context(chunks)
        user_prompt = (
            f"Context Passages from Research Paper '{resolved_title}':\n"
            f"{context_block}\n\n"
            f"Instructions:\n"
            f"Generate a clear, 2-to-3 paragraph Executive Academic Summary synthesizing: "
            f"1. The core problem and research motivation.\n"
            f"2. The primary proposed methodology and technical innovations.\n"
            f"3. Key empirical findings and scientific impact.\n\n"
            f"Provide exact page citations e.g. [{resolved_title}, Page X] for every key claim. "
            f"Do not extrapolate beyond the provided text."
        )

        summary_text = self.llm_service.generate(
            prompt=user_prompt,
            system_prompt=self.system_prompt,
        )

        citations = extract_citations(chunks)
        citations_md = format_citations_markdown(citations)

        return {
            "overall_summary": summary_text,
            "has_context": True,
            "citations": citations,
            "citations_markdown": citations_md,
            "retrieved_chunks": chunks,
        }

    def summarize_paper(
        self,
        document_id: str,
        paper_title: Optional[str] = None,
        dimensions: Optional[List[str]] = None,
        mode: str = "comprehensive",
    ) -> Dict[str, Any]:
        """
        Execute full structured paper summarization across all 8 canonical dimensions
        and generate an Executive Overall Summary.

        Args:
            document_id (str): Target research paper ID in ChromaDB.
            paper_title (Optional[str]): Human-readable paper title.
            dimensions (Optional[List[str]]): Specific subset of dimensions to summarize.
                Defaults to all 8 canonical dimensions.
            mode (str): Execution mode:
                - 'comprehensive': Fast single-call optimization with aggregated context (recommended).
                - 'per_dimension': Individual targeted retrieval and generation per dimension.

        Returns:
            Dict[str, Any]: Complete structured summary object.
        """
        if not document_id or not document_id.strip():
            raise PaperNotFoundError("Document ID cannot be empty.")

        clean_doc_id = document_id.strip()
        resolved_title = paper_title or self._resolve_paper_title(clean_doc_id)

        target_dimension_keys = list(CANONICAL_DIMENSIONS.keys())
        if dimensions:
            # Filter valid dimension keys
            filtered_keys = []
            for d in dimensions:
                d_norm = d.strip().lower()
                for k, cfg in CANONICAL_DIMENSIONS.items():
                    if k == d_norm or cfg["title"].lower() == d_norm:
                        filtered_keys.append(k)
                        break
            if filtered_keys:
                target_dimension_keys = filtered_keys

        if mode == "per_dimension":
            return self._summarize_paper_per_dimension(
                clean_doc_id, resolved_title, target_dimension_keys
            )
        else:
            return self._summarize_paper_comprehensive(
                clean_doc_id, resolved_title, target_dimension_keys
            )

    def _summarize_paper_per_dimension(
        self,
        document_id: str,
        paper_title: str,
        dimension_keys: List[str],
    ) -> Dict[str, Any]:
        """Execute summarization by querying each dimension sequentially."""
        overall_res = self.generate_overall_summary(
            document_id=document_id, paper_title=paper_title
        )

        dim_results: Dict[str, Dict[str, Any]] = {}
        all_chunks: List[Dict[str, Any]] = list(overall_res.get("retrieved_chunks", []))

        for key in dimension_keys:
            dim_res = self.summarize_dimension(
                document_id=document_id,
                dimension_key=key,
                paper_title=paper_title,
            )
            dim_title = CANONICAL_DIMENSIONS[key]["title"]
            dim_results[dim_title] = {
                "content": dim_res["summary"],
                "citations": dim_res["citations"],
                "citations_markdown": dim_res["citations_markdown"],
                "has_context": dim_res["has_context"],
            }
            all_chunks.extend(dim_res.get("retrieved_chunks", []))

        aggregate_citations = extract_citations(all_chunks)
        aggregate_citations_md = format_citations_markdown(aggregate_citations)

        return {
            "document_id": document_id,
            "paper_title": paper_title,
            "overall_summary": overall_res["overall_summary"],
            "dimensions": dim_results,
            "citations": aggregate_citations,
            "citations_markdown": aggregate_citations_md,
            "has_context": overall_res["has_context"],
            "provider": self.llm_service.provider,
            "model": self.llm_service.model,
        }

    def _summarize_paper_comprehensive(
        self,
        document_id: str,
        paper_title: str,
        dimension_keys: List[str],
    ) -> Dict[str, Any]:
        """
        Execute fast, unified single-call summarization across the 8 dimensions.
        Aggregates representative context passages across the paper.
        """
        # Retrieve key passages using comprehensive multi-query aggregation across paper sections
        core_queries = [
            "Abstract, introduction, core research problem, motivation, and primary objectives.",
            "Proposed methodology, framework architecture, models, algorithms, and technical workflow.",
            "Benchmark datasets, corpus description, data preprocessing, and experimental setup.",
            "Quantitative results, empirical performance metrics, baseline comparisons, and findings.",
            "Primary scientific contributions, practical novelties, and key takeaways.",
            "Acknowledged limitations, computational constraints, failure cases, and future research scope.",
        ]

        aggregated_chunks: List[Dict[str, Any]] = []
        seen_chunk_ids = set()

        for q in core_queries:
            sub_chunks = self.retriever.retrieve(
                query=q,
                top_k=4,
                document_id=document_id,
            )
            for c in sub_chunks:
                cid = c.get("chunk_id")
                if cid and cid not in seen_chunk_ids:
                    seen_chunk_ids.add(cid)
                    aggregated_chunks.append(c)

        if not aggregated_chunks:
            # Fallback check: if multi-query yielded nothing, try broad query
            aggregated_chunks = self.retriever.retrieve(
                query=paper_title,
                top_k=10,
                document_id=document_id,
            )

        if not aggregated_chunks:
            return {
                "document_id": document_id,
                "paper_title": paper_title,
                "overall_summary": "No supporting context passages found for this paper in the database.",
                "dimensions": {
                    CANONICAL_DIMENSIONS[k]["title"]: {
                        "content": "Not explicitly stated in the retrieved passages of this paper.",
                        "citations": [],
                        "citations_markdown": "*No source citations found.*",
                        "has_context": False,
                    }
                    for k in dimension_keys
                },
                "citations": [],
                "citations_markdown": "*No source citations found.*",
                "has_context": False,
                "provider": self.llm_service.provider,
                "model": self.llm_service.model,
            }

        context_block = build_rag_context(aggregated_chunks)

        dim_instructions = []
        for idx, k in enumerate(dimension_keys, start=1):
            dim_cfg = CANONICAL_DIMENSIONS[k]
            dim_instructions.append(f"{idx}. {dim_cfg['title']}: Focus on {dim_cfg['focus']}.")

        instructions_str = "\n".join(dim_instructions)

        prompt = (
            f"Context Passages from Research Paper '{paper_title}':\n"
            f"{context_block}\n\n"
            f"Task: Generate a rigorous, structured academic summary of the paper.\n"
            f"Format your output EXACTLY with the following headers:\n\n"
            f"### Overall Summary\n"
            f"[Provide a 2-paragraph executive overview synthesizing problem, methodology, and outcome]\n\n"
            f"### Structured Dimensions\n"
            f"{instructions_str}\n\n"
            f"For each dimension, output:\n"
            f"#### <Dimension Title>\n"
            f"[Detailed evidence-grounded summary with in-text page citations e.g. [{paper_title}, Page X]. "
            f"If the paper does not use standard ML datasets/models (e.g. security, system, or theoretical analysis), describe the evaluated software components, libraries, frameworks, testbeds, or artifacts studied. "
            f"For limitations and future scope, synthesize author-acknowledged constraints, hardware barriers, assumptions, and open research questions. "
            f"Distinguish between explicitly stated details and reasonable domain interpretations based on context. "
            f"Only write 'Not explicitly stated in the retrieved passages of this paper' if the topic is completely absent from the paper.]\n\n"
            f"Strict Grounding: Cite exact page numbers for every key fact."
        )

        response_text = self.llm_service.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
        )

        # Parse structured output into overall summary and dimensions
        parsed = self._parse_structured_response(response_text, dimension_keys, paper_title)

        aggregate_citations = extract_citations(aggregated_chunks)
        aggregate_citations_md = format_citations_markdown(aggregate_citations)

        return {
            "document_id": document_id,
            "paper_title": paper_title,
            "overall_summary": parsed["overall_summary"],
            "dimensions": parsed["dimensions"],
            "raw_response": response_text,
            "citations": aggregate_citations,
            "citations_markdown": aggregate_citations_md,
            "retrieved_chunks": aggregated_chunks,
            "has_context": True,
            "provider": self.llm_service.provider,
            "model": self.llm_service.model,
        }

    def _parse_structured_response(
        self,
        raw_text: str,
        dimension_keys: List[str],
        paper_title: str,
    ) -> Dict[str, Any]:
        """Parse LLM output into overall summary and discrete dimension sections."""
        overall_summary = ""
        dimensions_dict: Dict[str, Dict[str, Any]] = {}

        # Extract Overall Summary
        overall_match = re.search(
            r"###\s*Overall Summary\s*\n(.*?)(?=\n###|\n####|\Z)",
            raw_text,
            re.DOTALL | re.IGNORECASE,
        )
        if overall_match:
            overall_summary = overall_match.group(1).strip()
        else:
            # Fallback: take text up to first ####
            first_h4 = raw_text.find("####")
            if first_h4 != -1:
                overall_summary = raw_text[:first_h4].replace("### Overall Summary", "").strip()
            else:
                overall_summary = raw_text.strip()

        # Extract Each Dimension
        for key in dimension_keys:
            dim_title = CANONICAL_DIMENSIONS[key]["title"]
            pattern = rf"####\s*{re.escape(dim_title)}\s*\n(.*?)(?=\n####|\n###|\Z)"
            match = re.search(pattern, raw_text, re.DOTALL | re.IGNORECASE)

            if match:
                content = match.group(1).strip()
            else:
                # Secondary looser search without ####
                sec_pattern = rf"{re.escape(dim_title)}[:\s*\n](.*?)(?=\n[0-9]+\.|\n####|\n###|\Z)"
                sec_match = re.search(sec_pattern, raw_text, re.DOTALL | re.IGNORECASE)
                if sec_match:
                    content = sec_match.group(1).strip()
                else:
                    content = "Not explicitly stated in the retrieved passages of this paper."

            dim_dict = {
                "content": content,
                "summary": content,
                "has_context": "not explicitly stated" not in content.lower(),
            }
            dimensions_dict[dim_title] = dim_dict

        return {
            "overall_summary": overall_summary,
            "dimensions": dimensions_dict,
        }
