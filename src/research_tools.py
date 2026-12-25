"""
Academic Research Tools Engine for ResearchMate AI.

Implements high-level academic research workflows:
1. Literature Review Generator (multi-paper synthesis across 8 academic sections)
2. Methodology Explainer (step-by-step breakdown with beginner-friendly toggle)
3. Research Quiz Generator (interactive self-assessment MCQs and conceptual questions)
4. Export Utilities (formatted Markdown and HTML reports)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from src.llm_service import LLMError, LLMService
from src.retriever import Retriever, get_retriever
from utils.citations import (
    build_rag_context,
    collect_broad_paper_chunks,
    extract_citations,
    filter_non_reference_chunks,
    format_citations_markdown,
)


class ResearchToolsError(Exception):
    """Base exception for research tools execution errors."""
    pass


class InsufficientDocumentsError(ResearchToolsError):
    """Raised when an operation requires more indexed documents than available."""
    pass


class ResearchToolsEngine:
    """Provides specialized academic research assistants powered by retrieval and LLM synthesis."""

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_service: Optional[LLMService] = None,
    ):
        self.retriever = retriever or get_retriever()
        self.llm_service = llm_service or LLMService()

    # -------------------------------------------------------------------------
    # 1. Literature Review Generator
    # -------------------------------------------------------------------------
    def generate_literature_review(
        self,
        doc_ids: List[str],
        topic_focus: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive, publication-grade academic literature review across multiple papers.

        Sections:
        1. Introduction & Context
        2. Overview of Existing Research
        3. Paper-wise Contributions
        4. Comparison of Methodological Approaches
        5. Common Findings & Scientific Consensus
        6. Limitations in Current Work
        7. Identified Research Gaps
        8. Concluding Observations & Trajectory
        """
        if not doc_ids or len(doc_ids) < 1:
            raise InsufficientDocumentsError("Literature review requires at least one indexed research paper.")

        queries = [
            "research problem objective background literature context",
            "proposed methodology architecture algorithm approach",
            "experimental results benchmarks performance metrics findings",
            "limitations challenges research gaps future work",
        ]

        # Retrieve representative non-reference chunks fairly for EVERY document
        per_paper_budget = max(3, min(6, 12 // len(doc_ids)))
        per_paper_chunks: List[List[Dict[str, Any]]] = []
        for d_id in doc_ids:
            p_chunks = collect_broad_paper_chunks(
                retriever=self.retriever,
                document_id=d_id,
                queries=queries,
                per_query_k=3,
                max_chunks=per_paper_budget,
            )
            if not p_chunks:
                try:
                    p_chunks = self.retriever.retrieve(
                        query="research paper overview methodology results",
                        top_k=4,
                        document_id=d_id,
                    )
                except Exception:
                    p_chunks = []
            per_paper_chunks.append(p_chunks)

        # Interleave round-robin across papers so every paper is thoroughly represented
        seen_ids = set()
        unique_chunks: List[Dict[str, Any]] = []
        max_len = max((len(lst) for lst in per_paper_chunks), default=0)
        for i in range(max_len):
            for lst in per_paper_chunks:
                if i < len(lst):
                    c = lst[i]
                    cid = c.get("chunk_id", c.get("text", "")[:40])
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        unique_chunks.append(c)

        if not unique_chunks:
            return {
                "review_markdown": "Insufficient document context was retrieved to construct a literature review.",
                "citations": [],
                "doc_ids": doc_ids,
            }

        selected_chunks = unique_chunks[:12]
        context_str = build_rag_context(selected_chunks)

        system_prompt = (
            "You are a distinguished academic researcher and literature review author. "
            "Your task is to synthesize a formal, clean, and deeply grounded Literature Review "
            "covering ALL uploaded research papers presented in the passages below.\n\n"
            "MANDATORY REQUIREMENTS:\n"
            "1. Multi-Paper Coverage: Discuss EVERY paper present in the context passages, synthesizing themes, similarities, differences, and cross-paper gaps.\n"
            "2. Grounding: Only make claims supported by the passages. Never invent authors, papers, or dates.\n"
            "3. Clean Attribution: Source citations are listed separately in 'Sources & References'. Mention paper names naturally when attributing paper-specific contributions, and NEVER insert repetitive [Filename.pdf, Page N] brackets, 'Passage N' labels, or 【】 brackets.\n"
            "4. Structure: Organize cleanly with academic headings and cohesive synthesis.\n"
            "5. Missing Info: Omit absent optional sub-details rather than writing stock disclaimers like 'Not explicitly covered in the analyzed literature.'"
        )

        topic_note = f"Specific Focus: {topic_focus}\n" if topic_focus else ""

        prompt = f"""Synthesize a structured academic Literature Review from the research paper context below.
{topic_note}
REQUIRED SECTIONS:
# Academic Literature Review

### 1. Introduction & Theoretical Context
(Set the background, problem domain, and importance of the analyzed research)

### 2. Overview of Analyzed Research
(Summarize the scope and core themes of the included papers)

### 3. Paper-wise Key Contributions
(Summarize what each specific paper brings to the field with exact citations)

### 4. Comparison of Methodological Approaches
(Contrast the models, algorithms, and experimental architectures used)

### 5. Common Findings & Scientific Consensus
(Highlight findings where authors agree or demonstrate complementary outcomes)

### 6. Identified Research Limitations
(Synthesize author-acknowledged constraints, hardware barriers, or assumptions)

### 7. Critical Research Gaps
(Identify unexplored problems, dataset deficiencies, or methodological omissions)

### 8. Concluding Observations & Future Trajectory
(Provide high-level takeaway summarizing the current frontier and next steps)

---
CONTEXT PASSAGES:
{context_str}
"""
        response_text = self.llm_service.generate(prompt=prompt, system_prompt=system_prompt)
        citations = extract_citations(selected_chunks)

        return {
            "review_markdown": response_text,
            "citations": citations,
            "doc_ids": doc_ids,
            "generated_at": datetime.utcnow().isoformat(),
        }

    # -------------------------------------------------------------------------
    # 2. Methodology Explainer
    # -------------------------------------------------------------------------
    def explain_methodology(
        self,
        doc_id: str,
        beginner_friendly: bool = False,
    ) -> Dict[str, Any]:
        """
        Produce a clear, structured breakdown of a paper's methodology and technical framework.
        """
        queries = [
            "proposed methodology approach framework architecture design",
            "algorithm mathematical formulation pseudocode processing stages",
            "inputs outputs training pipeline data flow",
        ]

        unique_chunks = collect_broad_paper_chunks(
            retriever=self.retriever,
            document_id=doc_id,
            queries=queries,
            per_query_k=4,
            max_chunks=10,
        )

        if not unique_chunks:
            return {
                "explanation_markdown": "Could not retrieve sufficient methodology context for this paper.",
                "citations": [],
                "doc_id": doc_id,
            }

        context_str = build_rag_context(unique_chunks)

        style_instruction = (
            "Explain in clear, intuitive terms with concrete examples while preserving technical accuracy."
            if beginner_friendly
            else "Provide an in-depth, rigorous scientific breakdown suitable for researchers and engineers."
        )

        system_prompt = (
            "You are an expert AI professor specializing in research paper methodologies. "
            f"{style_instruction} "
            "Rely strictly on the provided context passages. Keep prose clean without repetitive "
            "[Filename.pdf, Page N] brackets or 'Passage N' labels (sources are shown separately), "
            "and omit unavailable sub-details instead of inserting filler disclaimers."
        )

        prompt = f"""Explain the methodology of the research paper in structured detail based ONLY on the context below.

STRUCTURE TO FOLLOW:
## 🔬 Methodology Breakdown

### 1. Core Concept & Objective
- **What it does:** (Plain explanation of the approach)
- **Why it was developed:** (The core problem it aims to solve)

### 2. Processing Pipeline & Stages
(Step-by-step description of how data or information flows through the proposed system)

### 3. Key Algorithms & Mathematical Principles
(Describe the algorithms, equations, loss functions, or heuristics used in clean prose without inline citation brackets)

### 4. System Inputs & Expected Outputs
- **Inputs:** (Format, features, or modalities accepted)
- **Outputs:** (Predictions, representations, or decisions produced)

### 5. Architectural Strengths & Inherent Trade-offs
- **Advantages:** (What makes this methodology superior)
- **Trade-offs / Limitations:** (Computational cost, data requirements, or assumptions)

---
CONTEXT PASSAGES:
{context_str}
"""
        response_text = self.llm_service.generate(prompt=prompt, system_prompt=system_prompt)
        citations = extract_citations(unique_chunks[:10])

        return {
            "explanation_markdown": response_text,
            "citations": citations,
            "doc_id": doc_id,
            "beginner_friendly": beginner_friendly,
        }

    # -------------------------------------------------------------------------
    # 3. Research Quiz Generator
    # -------------------------------------------------------------------------
    def generate_quiz(
        self,
        doc_id: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        num_questions: int = 5,
    ) -> Dict[str, Any]:
        """
        Generate interactive assessment questions (MCQs, short answer, and concept questions)
        grounded in the paper's actual findings and methodology.
        """
        target_ids = doc_ids or ([doc_id] if doc_id else None)
        queries = [
            "core concept objective methodology key findings results limitations",
            "novel contributions benchmarks dataset evaluation",
        ]

        chunks = []
        for q in queries:
            try:
                retrieved = self.retriever.retrieve(
                    query=q,
                    top_k=4,
                    filter_doc_ids=target_ids,
                    min_similarity=0.25,
                )
                chunks.extend(retrieved)
            except Exception:
                continue

        seen = set()
        unique_chunks = []
        for c in chunks:
            cid = c.get("chunk_id", c.get("text", "")[:40])
            if cid not in seen:
                seen.add(cid)
                unique_chunks.append(c)

        if not unique_chunks:
            return {
                "quiz_markdown": "Insufficient paper context available to formulate quiz questions.",
                "citations": [],
            }

        context_str = build_rag_context(unique_chunks[:8])

        system_prompt = (
            "You are an academic assessment designer. Create educational research quiz questions "
            "based strictly on the factual details presented in the context passages. "
            "Ensure every question has an unambiguous correct answer verifiable in the context."
        )

        prompt = f"""Generate a {num_questions}-question Research Comprehension Quiz based on the passages below.

Include a balanced mix:
- 3 Multiple Choice Questions (with options A, B, C, D)
- 2 Conceptual / Short-Answer Comprehension Questions

FORMAT EACH QUESTION CLEARLY IN MARKDOWN (do NOT use HTML <details> tags and do NOT write 'Passage N'):
### Question N: [Question text]
(For MCQs: list options A, B, C, D)

> **Answer:** [Correct answer]  
> **Explanation:** [Concise explanation citing [Paper Title, Page N]]

---
CONTEXT PASSAGES:
{context_str}
"""
        response_text = self.llm_service.generate(prompt=prompt, system_prompt=system_prompt)
        citations = extract_citations(unique_chunks[:8])

        return {
            "quiz_markdown": response_text,
            "citations": citations,
            "doc_ids": target_ids,
        }

    # -------------------------------------------------------------------------
    # 4. Report Exporter
    # -------------------------------------------------------------------------
    @staticmethod
    def format_export_report(
        title: str,
        content: str,
        report_type: str = "Research Report",
        citations: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Create a cleanly formatted, standalone Markdown document suitable for download/export."""
        now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        citations_md = format_citations_markdown(citations) if citations else "_No explicit citations recorded._"

        report = f"""# {title}
**Report Type:** {report_type}  
**Generated by:** ResearchMate AI — Your Personal AI-Powered Research Assistant  
**Date:** {now_str}  

---

{content}

---

## 📚 Verifiable References & Source Citations
{citations_md}

---
_Generated with deterministic grounding (temperature=0.0). Verify critical findings directly in primary literature._
"""
        return report
