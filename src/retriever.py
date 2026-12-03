"""
Semantic Search and Relevant Context Retrieval Module.

Connects user natural-language queries with Sentence Transformers embeddings
and ChromaDB persistent vector storage to retrieve ranked, page-attributed context chunks.
"""

from typing import Any, Dict, List, Optional
import re
import numpy as np

from src.embeddings import EmbeddingService, EmbeddingError
from src.vector_store import VectorStore, VectorStoreError
from utils.citations import filter_non_reference_chunks, is_reference_chunk


# -----------------------------------------------------------------------------
# Custom Exceptions for Retrieval Engine
# -----------------------------------------------------------------------------
class RetrievalError(Exception):
    """Base exception for all semantic retrieval failures."""
    pass


class InvalidQueryError(RetrievalError):
    """Raised when a user search query is empty, whitespace, or invalid."""
    pass


# -----------------------------------------------------------------------------
# Semantic Context Retriever
# -----------------------------------------------------------------------------
class Retriever:
    """
    Coordinates query vectorization and semantic vector search in ChromaDB.
    Retrieves ranked passages with cosine similarity scores and page metadata.
    """

    DEFAULT_TOP_K = 5
    MAX_TOP_K = 10
    MIN_TOP_K = 1

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_service: Optional[EmbeddingService] = None,
    ):
        """
        Initialize the Retriever.

        Supports dependency injection for modularity and unit test mocking.

        Args:
            vector_store (Optional[VectorStore]): Instance of VectorStore.
                Defaults to creating a new VectorStore instance.
            embedding_service (Optional[EmbeddingService]): Instance of EmbeddingService.
                Defaults to creating a new EmbeddingService instance.
        """
        self.vector_store = vector_store or VectorStore()
        self.embedding_service = embedding_service or EmbeddingService()

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        document_id: Optional[str] = None,
        min_similarity: Optional[float] = None,
        filter_doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute semantic search for a natural-language query.

        Algorithm:
        1. Validates query text and search parameters.
        2. Checks if ChromaDB contains indexed documents.
        3. Vectorizes the query into a 384-dimensional unit vector using EmbeddingService.
        4. Queries ChromaDB using Cosine distance:
           Distance: d = 1 - cos(u, v)
           Similarity Score: score = 1.0 - d
        5. Filters by optional document_id or filter_doc_ids and minimum similarity threshold.
        6. Returns results sorted descending by relevance score.

        Args:
            query (str): The natural-language research question.
            top_k (int): Number of top passages to retrieve (1 to 10). Default: 5.
            document_id (Optional[str]): If provided, limits search to a specific paper.
            min_similarity (Optional[float]): Optional threshold (0.0 to 1.0) to exclude
                low-similarity matches.
            filter_doc_ids (Optional[List[str]]): Optional list of paper IDs to restrict search.

        Returns:
            List[Dict[str, Any]]: Ranked passages with metadata and similarity scores.

        Raises:
            InvalidQueryError: If query is empty or whitespace.
            ValueError: If top_k or min_similarity is invalid.
            RetrievalError: If vectorization or database search fails.
        """
        # 1. Validate query input
        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("Query must be a non-empty string.")

        # 2. Validate top_k
        if not isinstance(top_k, int) or top_k < self.MIN_TOP_K:
            raise ValueError(
                f"top_k must be an integer >= {self.MIN_TOP_K}, got {top_k}."
            )
        effective_top_k = min(top_k, self.MAX_TOP_K)

        # 3. Validate optional similarity threshold
        if min_similarity is not None:
            if not (0.0 <= min_similarity <= 1.0):
                raise ValueError(
                    f"min_similarity must be between 0.0 and 1.0, got {min_similarity}."
                )

        # 4. Check if collection is empty
        try:
            total_records = self.vector_store.count()
        except Exception as exc:
            raise RetrievalError(f"Failed to access vector store: {exc}") from exc

        if total_records == 0:
            return []

        # 5. Generate query embedding
        try:
            query_vector = self.embedding_service.embed_query(query.strip())
        except Exception as exc:
            raise RetrievalError(f"Failed to generate query embedding: {exc}") from exc

        # 6. Execute ChromaDB vector search
        try:
            raw_results = self.vector_store.search_similar_chunks(
                query_embedding=query_vector,
                top_k=effective_top_k,
                document_id=document_id,
                filter_doc_ids=filter_doc_ids,
            )
        except Exception as exc:
            raise RetrievalError(f"Vector database search failed: {exc}") from exc

        # 7. Format, threshold-filter, and sort results
        ranked_results: List[Dict[str, Any]] = []

        for item in raw_results:
            score = float(item.get("similarity_score", 0.0))

            # Apply similarity threshold if specified
            if min_similarity is not None and score < min_similarity:
                continue

            meta = item.get("metadata", {})
            text = item.get("text", "")

            ranked_results.append(
                {
                    "chunk_id": str(item.get("chunk_id", "")),
                    "document_id": str(meta.get("document_id", "")),
                    "paper_title": str(meta.get("paper_title", "Untitled Paper")),
                    "page_number": int(meta.get("page_number", 1)),
                    "chunk_index": int(meta.get("chunk_index", 1)),
                    "character_count": int(meta.get("character_count", len(text))),
                    "text": str(text),
                    "similarity_score": round(score, 5),
                    "distance": float(item.get("distance", 0.0)),
                    "metadata": meta,
                }
            )

        # Guarantee strict descending order by similarity score
        ranked_results.sort(key=lambda r: r["similarity_score"], reverse=True)

        # Hybrid keyword boost: when querying a specific document on a real VectorStore,
        # supplement dense retrieval with strong exact-keyword matches (e.g. 'limitations', 'xgboost')
        if document_id and ranked_results and (min_similarity is None or min_similarity <= 0.5):
            try:
                get_chunks_fn = getattr(self.vector_store, "get_document_chunks", None)
                all_doc_chunks = get_chunks_fn(document_id) if callable(get_chunks_fn) else None
                if isinstance(all_doc_chunks, list) and all_doc_chunks:
                    stopwords = {
                        "what", "which", "where", "when", "that", "this", "these", "those",
                        "with", "from", "into", "about", "paper", "papers", "research", "study",
                        "authors", "used", "does", "have", "both", "their", "there", "how",
                    }
                    q_terms = {
                        w for w in re.findall(r"[a-zA-Z0-9]{4,}", query.lower()) if w not in stopwords
                    }
                    if q_terms:
                        # Weight rarer terms much higher than ubiquitous paper-wide words
                        total_doc_chunks = max(1, len(all_doc_chunks))
                        expanded_terms = set()
                        for t in q_terms:
                            expanded_terms.add(t)
                            if t.endswith("s") and len(t) > 4:
                                expanded_terms.add(t[:-1])
                        term_weights = {}
                        for t in expanded_terms:
                            df = sum(1 for ch in all_doc_chunks if t in ch.get("text", "").lower())
                            if 0 < df < total_doc_chunks * 0.45:
                                term_weights[t] = 1.0 / df

                        existing_ids = {r["chunk_id"] for r in ranked_results}
                        lexical_hits = []
                        for c in all_doc_chunks:
                            if c["chunk_id"] in existing_ids or is_reference_chunk(c.get("text", "")):
                                continue
                            txt_low = c.get("text", "").lower()
                            score_sum = sum(w for t, w in term_weights.items() if t in txt_low)
                            if score_sum > 0:
                                lexical_hits.append((score_sum, c))
                        lexical_hits.sort(key=lambda x: x[0], reverse=True)
                        top_score = ranked_results[0]["similarity_score"] if ranked_results else 0.5
                        for idx, (score_sum, c) in enumerate(lexical_hits[:2]):
                            if score_sum >= 0.05:
                                c_copy = dict(c)
                                c_copy["similarity_score"] = round(max(0.35, top_score - 0.01 * (idx + 1)), 5)
                                c_copy["distance"] = round(1.0 - c_copy["similarity_score"], 5)
                                ranked_results.append(c_copy)
                        ranked_results.sort(key=lambda r: r["similarity_score"], reverse=True)
                        ranked_results = ranked_results[:effective_top_k]
            except Exception:
                pass

        return ranked_results

    def retrieve_balanced(
        self,
        query: str,
        doc_ids: List[str],
        per_doc_k: int = 4,
        max_total: int = 10,
        min_similarity: Optional[float] = None,
        exclude_references: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve semantically relevant chunks fairly across multiple documents so a larger paper
        does not crowd out smaller papers, interleaving chunks in round-robin order.
        """
        if not doc_ids:
            return self.retrieve(query=query, top_k=min(max_total, self.MAX_TOP_K), min_similarity=min_similarity)

        per_doc_lists: List[List[Dict[str, Any]]] = []
        candidate_k = min(self.MAX_TOP_K, max(per_doc_k + 2, 6))

        for d_id in doc_ids:
            chunks = self.retrieve(
                query=query,
                top_k=candidate_k,
                document_id=d_id,
                min_similarity=min_similarity,
            )
            if exclude_references:
                chunks = filter_non_reference_chunks(chunks, query)
            per_doc_lists.append(chunks[:per_doc_k])

        interleaved: List[Dict[str, Any]] = []
        seen_cids = set()
        max_len = max((len(lst) for lst in per_doc_lists), default=0)
        for i in range(max_len):
            for lst in per_doc_lists:
                if i < len(lst):
                    c = lst[i]
                    cid = c.get("chunk_id")
                    if cid not in seen_cids:
                        seen_cids.add(cid)
                        interleaved.append(c)
                        if len(interleaved) >= max_total:
                            return interleaved
        return interleaved


# -----------------------------------------------------------------------------
# Module Convenience Factory
# -----------------------------------------------------------------------------
def get_retriever(
    vector_store: Optional[VectorStore] = None,
    embedding_service: Optional[EmbeddingService] = None,
) -> Retriever:
    """
    Factory function returning an initialized Retriever instance.
    """
    return Retriever(
        vector_store=vector_store,
        embedding_service=embedding_service,
    )
