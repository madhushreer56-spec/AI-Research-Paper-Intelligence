"""
Performance Benchmarking and Evaluation Module.

Provides comprehensive measurement and evaluation of:
1. Component Latency Profiling:
   - PDF extraction time
   - Text cleaning & chunking time
   - Embedding generation time
   - ChromaDB insertion time
   - Semantic retrieval latency
   - RAG query response time
   - Structured summarization time
   - Multi-paper comparison time
   - Cross-paper insights time
2. Information Retrieval (IR) Evaluation:
   - Precision@K
   - Recall@K
   - Mean Reciprocal Rank (MRR)
3. Citation Quality & Validity Evaluation:
   - Title existence in collection
   - Page number bounds validation (1 <= page <= total_pages)
   - Lexical evidence support score
   - Separation of automated checks from human verification
4. Benchmarking Export (CSV and Markdown).
"""

from typing import Any, Dict, List, Optional, Set, Tuple, Union
from pathlib import Path
import time
import re
import pandas as pd
import numpy as np

from src.pdf_processor import PDFProcessor
from src.text_cleaner import clean_text
from src.text_chunker import TextChunker
from src.embeddings import EmbeddingService
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm_service import LLMService
from src.rag_pipeline import RAGPipeline
from src.summarizer import PaperSummarizer
from src.comparator import PaperComparator
from src.insights import ResearchInsightsEngine


# -----------------------------------------------------------------------------
# Custom Exceptions
# -----------------------------------------------------------------------------
class BenchmarkError(Exception):
    """Base exception for benchmarking and evaluation failures."""
    pass


class EmptyBenchmarkDatasetError(BenchmarkError):
    """Raised when an empty evaluation dataset or document set is provided."""
    pass


class InvalidEvaluationDataError(BenchmarkError):
    """Raised when evaluation queries or ground-truth labels are malformed."""
    pass


# -----------------------------------------------------------------------------
# 1. Performance Profiler (Latency & Throughput)
# -----------------------------------------------------------------------------
class PerformanceProfiler:
    """
    Measures execution latency, throughput, and success/failure status
    across each architectural component of the AI Research Paper Intelligence Platform.
    """

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_service: Optional[LLMService] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        """Initialize the profiler with optional dependency injection."""
        self.vector_store = vector_store or VectorStore()
        self.embedding_service = embedding_service or EmbeddingService()
        self.retriever = retriever or Retriever(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
        )
        self.llm_service = llm_service or LLMService()

    def profile_pdf_extraction(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Measure PDF text extraction latency using PDFProcessor."""
        path_obj = Path(file_path)
        if not path_obj.exists():
            return {
                "stage": "PDF Extraction",
                "status": "FAILED",
                "execution_time_seconds": 0.0,
                "execution_time_ms": 0.0,
                "input_size_bytes": 0,
                "output_pages": 0,
                "error": f"File not found: {path_obj}",
            }

        processor = PDFProcessor()
        start = time.perf_counter()
        try:
            pages = processor.extract_pages_from_file(path_obj)
            elapsed = time.perf_counter() - start
            return {
                "stage": "PDF Extraction",
                "status": "SUCCESS",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "input_size_bytes": path_obj.stat().st_size,
                "output_pages": len(pages),
                "error": None,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {
                "stage": "PDF Extraction",
                "status": "FAILED",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "input_size_bytes": path_obj.stat().st_size,
                "output_pages": 0,
                "error": str(exc),
            }

    def profile_text_chunking(
        self,
        pages: List[Dict[str, Any]],
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> Dict[str, Any]:
        """Measure text cleaning and sliding-window chunking latency."""
        if not pages:
            return {
                "stage": "Text Cleaning & Chunking",
                "status": "FAILED",
                "execution_time_seconds": 0.0,
                "execution_time_ms": 0.0,
                "total_characters": 0,
                "output_chunks": 0,
                "error": "No input pages provided.",
            }

        chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        total_chars = sum(len(p.get("text", "")) for p in pages)
        doc_id = pages[0].get("document_id", "doc_bench")
        paper_title = pages[0].get("paper_title", "bench.pdf")

        start = time.perf_counter()
        try:
            chunks = []
            for p in pages:
                p_chunks = chunker.chunk_page(
                    page_dict=p,
                    document_id=doc_id,
                    paper_title=paper_title,
                )
                chunks.extend(p_chunks)
            elapsed = time.perf_counter() - start
            return {
                "stage": "Text Cleaning & Chunking",
                "status": "SUCCESS",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "total_characters": total_chars,
                "output_chunks": len(chunks),
                "error": None,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {
                "stage": "Text Cleaning & Chunking",
                "status": "FAILED",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "total_characters": total_chars,
                "output_chunks": 0,
                "error": str(exc),
            }

    def profile_embedding_generation(
        self,
        texts: List[str],
        batch_size: int = 16,
    ) -> Dict[str, Any]:
        """Measure batch vector embedding generation latency."""
        if not texts:
            return {
                "stage": "Embedding Generation",
                "status": "FAILED",
                "execution_time_seconds": 0.0,
                "execution_time_ms": 0.0,
                "input_count": 0,
                "embedding_dimension": 0,
                "error": "Texts list cannot be empty.",
            }

        start = time.perf_counter()
        try:
            embeddings = self.embedding_service.generate_embeddings(
                texts=texts,
                batch_size=batch_size,
                normalize=True,
            )
            elapsed = time.perf_counter() - start
            return {
                "stage": "Embedding Generation",
                "status": "SUCCESS",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "input_count": len(texts),
                "embedding_dimension": embeddings.shape[1] if hasattr(embeddings, "shape") else 384,
                "error": None,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {
                "stage": "Embedding Generation",
                "status": "FAILED",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "input_count": len(texts),
                "embedding_dimension": 0,
                "error": str(exc),
            }

    def profile_chromadb_insertion(
        self,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Measure vector database insertion latency."""
        if not chunks:
            return {
                "stage": "ChromaDB Insertion",
                "status": "FAILED",
                "execution_time_seconds": 0.0,
                "execution_time_ms": 0.0,
                "chunks_inserted": 0,
                "error": "Chunks list cannot be empty.",
            }

        start = time.perf_counter()
        try:
            inserted_count = self.vector_store.add_chunks(chunks)
            elapsed = time.perf_counter() - start
            return {
                "stage": "ChromaDB Insertion",
                "status": "SUCCESS",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "chunks_inserted": inserted_count,
                "error": None,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {
                "stage": "ChromaDB Insertion",
                "status": "FAILED",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "chunks_inserted": 0,
                "error": str(exc),
            }

    def profile_semantic_retrieval(
        self,
        query: str,
        top_k: int = 5,
        document_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Measure query vectorization and ChromaDB HNSW nearest neighbor search latency."""
        start = time.perf_counter()
        try:
            results = self.retriever.retrieve(
                query=query,
                top_k=top_k,
                document_id=document_id,
            )
            elapsed = time.perf_counter() - start
            return {
                "stage": "Semantic Retrieval",
                "status": "SUCCESS",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "query": query,
                "retrieved_count": len(results),
                "error": None,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {
                "stage": "Semantic Retrieval",
                "status": "FAILED",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "query": query,
                "retrieved_count": 0,
                "error": str(exc),
            }

    def profile_rag_query(
        self,
        query: str,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Measure end-to-end RAG response latency (retrieval + prompt + LLM call)."""
        pipeline = RAGPipeline(
            retriever=self.retriever,
            llm_service=self.llm_service,
        )
        start = time.perf_counter()
        try:
            resp = pipeline.answer_question(query=query, top_k=top_k)
            elapsed = time.perf_counter() - start
            return {
                "stage": "RAG Q&A Query",
                "status": "SUCCESS",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "query": query,
                "citations_count": len(resp.get("citations", [])),
                "has_context": resp.get("has_context", False),
                "error": None,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {
                "stage": "RAG Q&A Query",
                "status": "FAILED",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "query": query,
                "citations_count": 0,
                "has_context": False,
                "error": str(exc),
            }

    def profile_summarization(
        self,
        document_id: str,
        mode: str = "comprehensive",
    ) -> Dict[str, Any]:
        """Measure structured summarization latency."""
        summarizer = PaperSummarizer(
            retriever=self.retriever,
            llm_service=self.llm_service,
        )
        start = time.perf_counter()
        try:
            res = summarizer.summarize_paper(document_id=document_id, mode=mode)
            elapsed = time.perf_counter() - start
            return {
                "stage": "Structured Summarization",
                "status": "SUCCESS",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "document_id": document_id,
                "mode": mode,
                "dimensions_count": len(res.get("dimensions", {})),
                "error": None,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {
                "stage": "Structured Summarization",
                "status": "FAILED",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "document_id": document_id,
                "mode": mode,
                "dimensions_count": 0,
                "error": str(exc),
            }

    def profile_comparison(
        self,
        document_ids: List[str],
    ) -> Dict[str, Any]:
        """Measure multi-paper comparison latency."""
        comparator = PaperComparator(
            retriever=self.retriever,
            llm_service=self.llm_service,
        )
        start = time.perf_counter()
        try:
            res = comparator.compare_papers(document_ids=document_ids)
            elapsed = time.perf_counter() - start
            return {
                "stage": "Multi-Paper Comparison",
                "status": "SUCCESS",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "compared_count": len(document_ids),
                "dimensions_count": len(res.get("dimensions", [])),
                "error": None,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {
                "stage": "Multi-Paper Comparison",
                "status": "FAILED",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "compared_count": len(document_ids),
                "dimensions_count": 0,
                "error": str(exc),
            }

    def profile_insights(
        self,
        document_ids: List[str],
    ) -> Dict[str, Any]:
        """Measure cross-paper research insights generation latency."""
        engine = ResearchInsightsEngine(
            retriever=self.retriever,
            llm_service=self.llm_service,
        )
        start = time.perf_counter()
        try:
            res = engine.generate_insights(document_ids=document_ids)
            elapsed = time.perf_counter() - start
            return {
                "stage": "Cross-Paper Insights",
                "status": "SUCCESS",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "analyzed_count": len(document_ids),
                "has_chronology": res.get("has_chronological_data", False),
                "error": None,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return {
                "stage": "Cross-Paper Insights",
                "status": "FAILED",
                "execution_time_seconds": round(elapsed, 4),
                "execution_time_ms": round(elapsed * 1000, 2),
                "analyzed_count": len(document_ids),
                "has_chronology": False,
                "error": str(exc),
            }


# -----------------------------------------------------------------------------
# 2. Information Retrieval (IR) Evaluation Engine
# -----------------------------------------------------------------------------
class RetrievalEvaluator:
    """
    Evaluates semantic vector retrieval quality using standard Information Retrieval (IR) metrics:
    Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).
    """

    @staticmethod
    def precision_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int,
    ) -> float:
        """
        Compute Precision@K.

        Precision@K = |{r_1, ..., r_k} ∩ Relevant| / K
        """
        if k <= 0:
            raise ValueError(f"k must be positive. Received: {k}")
        if not retrieved_ids or not relevant_ids:
            return 0.0

        top_k_ids = retrieved_ids[:k]
        relevant_retrieved = sum(1 for item in top_k_ids if item in relevant_ids)
        return round(relevant_retrieved / k, 4)

    @staticmethod
    def recall_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int,
    ) -> float:
        """
        Compute Recall@K.

        Recall@K = |{r_1, ..., r_k} ∩ Relevant| / |Relevant|
        """
        if k <= 0:
            raise ValueError(f"k must be positive. Received: {k}")
        if not relevant_ids:
            return 0.0
        if not retrieved_ids:
            return 0.0

        top_k_ids = retrieved_ids[:k]
        relevant_retrieved = sum(1 for item in top_k_ids if item in relevant_ids)
        return round(relevant_retrieved / len(relevant_ids), 4)

    @staticmethod
    def reciprocal_rank(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
    ) -> float:
        """
        Compute Reciprocal Rank (RR).

        RR = 1 / rank of first relevant item (or 0.0 if none retrieved)
        """
        if not retrieved_ids or not relevant_ids:
            return 0.0

        for rank, item in enumerate(retrieved_ids, start=1):
            if item in relevant_ids:
                return round(1.0 / rank, 4)
        return 0.0

    @classmethod
    def mean_reciprocal_rank(
        cls,
        queries_retrieved: List[List[str]],
        queries_relevant: List[Set[str]],
    ) -> float:
        """
        Compute Mean Reciprocal Rank (MRR) across a list of test queries.

        MRR = (1 / |Q|) * sum_{i=1}^{|Q|} RR_i
        """
        if not queries_retrieved or not queries_relevant:
            return 0.0
        if len(queries_retrieved) != len(queries_relevant):
            raise InvalidEvaluationDataError("Mismatched query results and ground truth counts.")

        reciprocal_ranks = [
            cls.reciprocal_rank(retrieved, relevant)
            for retrieved, relevant in zip(queries_retrieved, queries_relevant)
        ]
        return round(float(np.mean(reciprocal_ranks)), 4)

    def evaluate_retrieval_dataset(
        self,
        dataset: List[Dict[str, Any]],
        retriever: Optional[Retriever] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Evaluate a benchmark test dataset of queries and ground-truth document IDs.

        Args:
            dataset (List[Dict[str, Any]]): List of query dictionaries containing:
                - 'query': Natural language question.
                - 'relevant_document_ids': Set or List of target document IDs.
            retriever (Optional[Retriever]): Retriever instance to evaluate.
            top_k (int): Cutoff K for metrics. Default: 5.

        Returns:
            Dict[str, Any]: Aggregated metrics and per-query breakdown table.
        """
        if not dataset:
            raise EmptyBenchmarkDatasetError("Retrieval evaluation dataset cannot be empty.")

        target_retriever = retriever or Retriever()

        results_breakdown: List[Dict[str, Any]] = []
        all_retrieved: List[List[str]] = []
        all_relevant: List[Set[str]] = []

        for item in dataset:
            q = item.get("query", "").strip()
            rel_docs = set(item.get("relevant_document_ids", []))

            if not q or not rel_docs:
                continue

            try:
                retrieved_chunks = target_retriever.retrieve(query=q, top_k=top_k)
                # Map retrieved chunk to document_id
                retrieved_doc_ids = [
                    c.get("document_id") or c.get("metadata", {}).get("document_id", "")
                    for c in retrieved_chunks
                ]
            except Exception:
                retrieved_doc_ids = []

            p_at_k = self.precision_at_k(retrieved_doc_ids, rel_docs, k=top_k)
            r_at_k = self.recall_at_k(retrieved_doc_ids, rel_docs, k=top_k)
            rr = self.reciprocal_rank(retrieved_doc_ids, rel_docs)

            results_breakdown.append(
                {
                    "query": q,
                    "target_documents": list(rel_docs),
                    "retrieved_documents": retrieved_doc_ids,
                    f"precision@{top_k}": p_at_k,
                    f"recall@{top_k}": r_at_k,
                    "reciprocal_rank": rr,
                }
            )
            all_retrieved.append(retrieved_doc_ids)
            all_relevant.append(rel_docs)

        if not results_breakdown:
            return {
                "total_queries": 0,
                f"mean_precision@{top_k}": 0.0,
                f"mean_recall@{top_k}": 0.0,
                "mean_reciprocal_rank": 0.0,
                "breakdown": [],
            }

        mean_p = round(float(np.mean([r[f"precision@{top_k}"] for r in results_breakdown])), 4)
        mean_r = round(float(np.mean([r[f"recall@{top_k}"] for r in results_breakdown])), 4)
        mrr = self.mean_reciprocal_rank(all_retrieved, all_relevant)

        return {
            "total_queries": len(results_breakdown),
            "top_k": top_k,
            f"mean_precision@{top_k}": mean_p,
            f"mean_recall@{top_k}": mean_r,
            "mean_reciprocal_rank": mrr,
            "breakdown": results_breakdown,
        }


# -----------------------------------------------------------------------------
# 3. Citation Quality & Validity Evaluator
# -----------------------------------------------------------------------------
class CitationEvaluator:
    """
    Evaluates citation integrity, verifiable page numbers, and lexical evidence coverage.
    Explicitly separates automatically checkable structural metrics from human factual support.
    """

    @staticmethod
    def validate_citation(
        citation: Dict[str, Any],
        known_documents: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Validate a single source citation dictionary against known document metadata.

        Checks:
        1. Document Title Validity: Matches an indexed paper in the database.
        2. Page Number Validity: 1 <= page_number <= total_pages of that paper.
        3. Document ID Match: Resolves correctly if document_id is present.

        Args:
            citation (Dict[str, Any]): Citation containing 'paper_title', 'page_number'.
            known_documents (Dict[str, Dict[str, Any]]): Dict mapping doc_id or title
                to {'total_pages': int, 'paper_title': str}.

        Returns:
            Dict[str, Any]: Validity audit dictionary.
        """
        paper_title = citation.get("paper_title", "").strip()
        page_num = citation.get("page_number")

        # 1. Title verification
        matched_doc = None
        for doc_id, meta in known_documents.items():
            if meta.get("paper_title", "").strip().lower() == paper_title.lower() or doc_id == citation.get("document_id"):
                matched_doc = meta
                break

        title_valid = matched_doc is not None

        # 2. Page bounds verification
        page_valid = False
        out_of_bounds = False
        max_page = None

        if isinstance(page_num, int) and page_num >= 1:
            if matched_doc and "total_pages" in matched_doc:
                max_page = matched_doc["total_pages"]
                if 1 <= page_num <= max_page:
                    page_valid = True
                else:
                    out_of_bounds = True
            else:
                # If total_pages unknown, page >= 1 is conditionally valid
                page_valid = True

        return {
            "citation": citation,
            "title_valid": title_valid,
            "page_valid": page_valid,
            "out_of_bounds": out_of_bounds,
            "max_page": max_page,
            "status": "VALID" if (title_valid and page_valid and not out_of_bounds) else "INVALID",
        }

    @classmethod
    def evaluate_citations_batch(
        cls,
        citations: List[Dict[str, Any]],
        known_documents: Dict[str, Dict[str, Any]],
        answer_text: Optional[str] = None,
        retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Audit a collection of citations and measure automated lexical evidence support.

        Args:
            citations (List[Dict[str, Any]]): List of extracted citations.
            known_documents (Dict[str, Dict[str, Any]]): Mapping of documents and their page bounds.
            answer_text (Optional[str]): The synthesized text answer generated by RAG.
            retrieved_chunks (Optional[List[Dict[str, Any]]]): Raw passages provided to the LLM.

        Returns:
            Dict[str, Any]: Detailed citation evaluation metrics.
        """
        if not citations:
            return {
                "total_citations": 0,
                "valid_title_rate": 0.0,
                "valid_page_rate": 0.0,
                "out_of_bounds_count": 0,
                "lexical_support_score": 0.0,
                "audit_verdict": "NO_CITATIONS",
                "details": [],
                "evaluation_notice": "No citations available for evaluation.",
            }

        details = [cls.validate_citation(c, known_documents) for c in citations]

        valid_titles = sum(1 for d in details if d["title_valid"])
        valid_pages = sum(1 for d in details if d["page_valid"])
        out_of_bounds = sum(1 for d in details if d["out_of_bounds"])

        valid_title_rate = round(valid_titles / len(citations), 4)
        valid_page_rate = round(valid_pages / len(citations), 4)

        # Automated Lexical Support Score (Jaccard token overlap between answer and evidence)
        lexical_score = 0.0
        if answer_text and retrieved_chunks:
            answer_tokens = set(re.findall(r"\b[a-zA-Z]{3,}\b", answer_text.lower()))
            chunk_tokens = set()
            for chunk in retrieved_chunks:
                chunk_tokens.update(re.findall(r"\b[a-zA-Z]{3,}\b", chunk.get("text", "").lower()))

            if answer_tokens and chunk_tokens:
                overlap = answer_tokens.intersection(chunk_tokens)
                lexical_score = round(len(overlap) / len(answer_tokens), 4)

        verdict = (
            "AUTOMATICALLY_VALID"
            if (valid_title_rate == 1.0 and valid_page_rate == 1.0 and out_of_bounds == 0)
            else "STRUCTURAL_DEFECT_DETECTED"
        )

        return {
            "total_citations": len(citations),
            "valid_title_rate": valid_title_rate,
            "valid_page_rate": valid_page_rate,
            "out_of_bounds_count": out_of_bounds,
            "lexical_support_score": lexical_score,
            "audit_verdict": verdict,
            "details": details,
            "evaluation_notice": (
                "Automated checks verify title presence, page numerical bounds, and lexical overlap. "
                "Semantic factual truth requires human review against the original manuscript."
            ),
        }


# -----------------------------------------------------------------------------
# 4. Benchmark Report Formatter & Exporter
# -----------------------------------------------------------------------------
def format_benchmark_dataframe(latency_results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert a list of latency measurement dictionaries into a structured Pandas DataFrame."""
    rows = []
    for r in latency_results:
        rows.append(
            {
                "Component / Pipeline Stage": r.get("stage", "Unknown"),
                "Status": "🟢 SUCCESS" if r.get("status") == "SUCCESS" else "🔴 FAILED",
                "Latency (ms)": r.get("execution_time_ms", 0.0),
                "Latency (sec)": r.get("execution_time_seconds", 0.0),
                "Error Details": r.get("error") or "None",
            }
        )
    return pd.DataFrame(rows)


def build_benchmark_markdown_report(
    latency_df: pd.DataFrame,
    retrieval_eval: Optional[Dict[str, Any]] = None,
    citation_eval: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a downloadable Markdown benchmark report."""
    lines = [
        "# AI Research Paper Intelligence Platform: Performance Benchmark & Evaluation Report",
        "",
        "## 1. Component Execution Latency Benchmark",
        "",
    ]
    try:
        lines.append(latency_df.to_markdown(index=False))
    except Exception:
        lines.append(latency_df.to_string(index=False))

    if retrieval_eval and retrieval_eval.get("total_queries", 0) > 0:
        top_k = retrieval_eval.get("top_k", 5)
        lines.extend(
            [
                "",
                "## 2. Information Retrieval (IR) Quality Evaluation",
                f"- **Evaluated Queries:** {retrieval_eval['total_queries']}",
                f"- **Mean Precision@{top_k}:** {retrieval_eval[f'mean_precision@{top_k}'] * 100:.2f}%",
                f"- **Mean Recall@{top_k}:** {retrieval_eval[f'mean_recall@{top_k}'] * 100:.2f}%",
                f"- **Mean Reciprocal Rank (MRR):** {retrieval_eval['mean_reciprocal_rank']:.4f}",
                "",
                "> **Ground Truth Methodology:** Relevance ground truth is determined by manual alignment "
                "between scientific test queries and specific source document IDs.",
            ]
        )

    if citation_eval and citation_eval.get("total_citations", 0) > 0:
        lines.extend(
            [
                "",
                "## 3. Citation Validity & Integrity Audit",
                f"- **Total Citations Audited:** {citation_eval['total_citations']}",
                f"- **Valid Document Title Rate:** {citation_eval['valid_title_rate'] * 100:.1f}%",
                f"- **Valid Page Number Rate:** {citation_eval['valid_page_rate'] * 100:.1f}%",
                f"- **Out-of-Bounds Citations Detected:** {citation_eval['out_of_bounds_count']}",
                f"- **Lexical Evidence Support Score:** {citation_eval['lexical_support_score'] * 100:.1f}%",
                f"- **Automated Verification Verdict:** `{citation_eval['audit_verdict']}`",
                "",
                f"> **Notice:** {citation_eval.get('evaluation_notice', '')}",
            ]
        )

    return "\n".join(lines)
