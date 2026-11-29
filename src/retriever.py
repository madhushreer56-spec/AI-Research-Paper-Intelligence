"""
Semantic Search and Relevant Context Retrieval Module.

Connects user natural-language queries with Sentence Transformers embeddings
and ChromaDB persistent vector storage to retrieve ranked, page-attributed context chunks.
"""

from typing import Any, Dict, List, Optional
import numpy as np

from src.embeddings import EmbeddingService, EmbeddingError
from src.vector_store import VectorStore, VectorStoreError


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

        return ranked_results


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
