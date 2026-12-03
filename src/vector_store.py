"""
Vector Store Module for AI Research Paper Intelligence Platform.

Manages persistent ChromaDB vector database collections, stores document chunks,
their 384-dimensional embeddings, and metadata, and enables fast semantic similarity search.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import chromadb
from chromadb.config import Settings

from config.settings import CHROMA_DIR, CHROMA_COLLECTION_NAME


# -----------------------------------------------------------------------------
# Custom Exceptions for Vector Store Operations
# -----------------------------------------------------------------------------
class VectorStoreError(Exception):
    """Base exception for vector store and ChromaDB operations."""
    pass


class InvalidChunkDataError(VectorStoreError):
    """Raised when chunk data, embeddings, or metadata are malformed."""
    pass


class DocumentNotFoundError(VectorStoreError):
    """Raised when an operation targets a document ID that does not exist."""
    pass


# -----------------------------------------------------------------------------
# ChromaDB Vector Store Engine
# -----------------------------------------------------------------------------
class VectorStore:
    """
    Encapsulates persistent ChromaDB operations for indexing, querying,
    and managing research paper chunks and their embeddings.
    """

    EXPECTED_DIMENSION = 384

    def __init__(
        self,
        persist_directory: Optional[Union[Path, str]] = None,
        collection_name: str = CHROMA_COLLECTION_NAME,
    ):
        """
        Initialize the persistent ChromaDB client and retrieve or create the collection.

        Args:
            persist_directory (Path | str, optional): Directory on disk where ChromaDB
                stores SQLite and HNSW index files. Defaults to config.settings.CHROMA_DIR.
            collection_name (str): Name of the ChromaDB collection.
                Defaults to config.settings.CHROMA_COLLECTION_NAME ('research_papers').
        """
        self.persist_directory = Path(persist_directory) if persist_directory else CHROMA_DIR
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        try:
            # Initialize persistent client writing directly to disk
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(anonymized_telemetry=False),
            )
            # Use cosine distance for unit-normalized embeddings
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize ChromaDB persistent client at '{self.persist_directory}': {exc}"
            ) from exc

    def count(self) -> int:
        """
        Return the total number of chunks stored in the collection.

        Returns:
            int: Number of records in the collection.
        """
        return self.collection.count()

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Add or upsert a list of chunk dictionaries with their embeddings and metadata.

        Uses upsert to ensure that re-indexing the same document updates records
        without producing duplicate entries.

        Expected Chunk Structure:
            - chunk_id (str): Unique chunk identifier.
            - text (str): Chunk text content.
            - embedding (List[float] | np.ndarray): 384-dimensional embedding vector.
            - document_id (str, optional): Parent document ID.
            - paper_title (str, optional): Paper title or filename.
            - page_number (int, optional): 1-based page number.
            - chunk_index (int, optional): Index of the chunk on the page.
            - character_count (int, optional): Character count of the text.

        Args:
            chunks (List[Dict[str, Any]]): List of chunk dictionaries.

        Returns:
            int: Number of chunks added or updated in the collection.

        Raises:
            InvalidChunkDataError: If any chunk lacks text, valid embeddings, or has wrong dimensions.
        """
        if not chunks:
            return 0

        ids: List[str] = []
        documents: List[str] = []
        embeddings: List[List[float]] = []
        metadatas: List[Dict[str, Union[str, int, float, bool]]] = []

        for idx, chunk in enumerate(chunks):
            # 1. Validate chunk_id
            chunk_id = str(chunk.get("chunk_id", "")).strip()
            if not chunk_id:
                raise InvalidChunkDataError(f"Chunk at index {idx} is missing a valid 'chunk_id'.")

            # 2. Validate text
            text = chunk.get("text", "")
            if not text or not str(text).strip():
                raise InvalidChunkDataError(
                    f"Chunk '{chunk_id}' has empty text content."
                )

            # 3. Validate embedding vector
            raw_emb = chunk.get("embedding")
            if raw_emb is None:
                raise InvalidChunkDataError(
                    f"Chunk '{chunk_id}' is missing required 'embedding' vector."
                )

            # Convert numpy array or list to list of floats
            if isinstance(raw_emb, np.ndarray):
                emb_list = raw_emb.astype(float).tolist()
            elif isinstance(raw_emb, (list, tuple)):
                emb_list = [float(val) for val in raw_emb]
            else:
                raise InvalidChunkDataError(
                    f"Chunk '{chunk_id}' has unsupported embedding type '{type(raw_emb)}'."
                )

            # Check embedding dimensions
            if len(emb_list) != self.EXPECTED_DIMENSION:
                raise InvalidChunkDataError(
                    f"Chunk '{chunk_id}' has invalid embedding dimension ({len(emb_list)}). "
                    f"Expected exactly {self.EXPECTED_DIMENSION}."
                )

            # 4. Prepare sanitized ChromaDB-compatible metadata
            metadata: Dict[str, Union[str, int, float, bool]] = {
                "document_id": str(chunk.get("document_id", "unknown_doc")),
                "paper_title": str(chunk.get("paper_title", "Untitled Paper")),
                "page_number": int(chunk.get("page_number", 1)),
                "chunk_index": int(chunk.get("chunk_index", 1)),
                "character_count": int(chunk.get("character_count", len(text))),
            }

            ids.append(chunk_id)
            documents.append(str(text))
            embeddings.append(emb_list)
            metadatas.append(metadata)

        try:
            # Use upsert to handle both inserts and idempotency for re-runs
            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB upsert failed while adding {len(chunks)} chunks: {exc}"
            ) from exc

        return len(ids)

    def search_similar_chunks(
        self,
        query_embedding: Union[List[float], np.ndarray],
        top_k: int = 5,
        document_id: Optional[str] = None,
        filter_doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic similarity search against indexed chunks using cosine distance.

        Args:
            query_embedding (List[float] | np.ndarray): 384-dimensional query vector.
            top_k (int): Number of most similar chunks to return. Default: 5.
            document_id (str, optional): If provided, filters search strictly to this paper.
            filter_doc_ids (List[str], optional): If provided, limits search to this subset of papers.

        Returns:
            List[Dict[str, Any]]: Ranked list of matching chunks with similarity scores.

        Raises:
            InvalidChunkDataError: If query embedding has invalid dimensions.
        """
        if self.collection.count() == 0:
            return []

        # Validate query embedding
        if isinstance(query_embedding, np.ndarray):
            q_list = query_embedding.astype(float).tolist()
        else:
            q_list = [float(v) for v in query_embedding]

        if len(q_list) != self.EXPECTED_DIMENSION:
            raise InvalidChunkDataError(
                f"Query embedding dimension ({len(q_list)}) does not match expected {self.EXPECTED_DIMENSION}."
            )

        # Build optional metadata filter
        if document_id:
            where_filter = {"document_id": document_id}
        elif filter_doc_ids and len(filter_doc_ids) == 1:
            where_filter = {"document_id": filter_doc_ids[0]}
        elif filter_doc_ids and len(filter_doc_ids) > 1:
            where_filter = {"document_id": {"$in": filter_doc_ids}}
        else:
            where_filter = None

        # Clamp top_k to existing collection record count
        actual_top_k = min(max(1, top_k), self.collection.count())

        try:
            results = self.collection.query(
                query_embeddings=[q_list],
                n_results=actual_top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Error querying ChromaDB collection: {exc}") from exc

        formatted_results: List[Dict[str, Any]] = []

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for i in range(len(ids)):
            distance = float(distances[i]) if distances else 0.0
            # For cosine distance, similarity = 1 - distance
            similarity = max(0.0, min(1.0, 1.0 - distance))

            formatted_results.append(
                {
                    "chunk_id": ids[i],
                    "text": documents[i],
                    "metadata": metadatas[i],
                    "distance": round(distance, 5),
                    "similarity_score": round(similarity, 5),
                }
            )

        return formatted_results

    def get_document_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """
        Retrieve all stored chunks for a specific document sorted by (page_number, chunk_index).
        Enables balanced section/page coverage across Abstract, Methodology, Results, and Conclusions.
        """
        if not document_id or not document_id.strip() or self.collection.count() == 0:
            return []

        try:
            records = self.collection.get(
                where={"document_id": document_id.strip()},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Error reading document chunks from ChromaDB: {exc}") from exc

        ids = records.get("ids", [])
        documents = records.get("documents", [])
        metadatas = records.get("metadatas", [])

        chunks: List[Dict[str, Any]] = []
        for i in range(len(ids)):
            meta = metadatas[i] or {}
            text = documents[i] or ""
            chunks.append(
                {
                    "chunk_id": str(ids[i]),
                    "document_id": str(meta.get("document_id", document_id)),
                    "paper_title": str(meta.get("paper_title", "Untitled Paper")),
                    "page_number": int(meta.get("page_number", 1)),
                    "chunk_index": int(meta.get("chunk_index", 1)),
                    "character_count": int(meta.get("character_count", len(text))),
                    "text": str(text),
                    "similarity_score": 0.5,
                    "metadata": meta,
                }
            )

        chunks.sort(key=lambda c: (c["page_number"], c["chunk_index"]))
        return chunks

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Retrieve database statistics including total chunks, unique papers, and paper titles.

        Returns:
            Dict[str, Any]: Detailed collection statistics.
        """
        total_chunks = self.collection.count()

        if total_chunks == 0:
            return {
                "collection_name": self.collection_name,
                "persist_directory": str(self.persist_directory),
                "total_chunks": 0,
                "total_documents": 0,
                "documents": [],
            }

        # Query all metadatas to extract unique document metadata
        records = self.collection.get(include=["metadatas"])
        metadatas = records.get("metadatas", [])

        doc_summary: Dict[str, Dict[str, Any]] = {}
        for m in metadatas:
            d_id = m.get("document_id", "unknown")
            if d_id not in doc_summary:
                doc_summary[d_id] = {
                    "document_id": d_id,
                    "paper_title": m.get("paper_title", "Untitled"),
                    "chunk_count": 0,
                }
            doc_summary[d_id]["chunk_count"] += 1

        return {
            "collection_name": self.collection_name,
            "persist_directory": str(self.persist_directory),
            "total_chunks": total_chunks,
            "total_documents": len(doc_summary),
            "documents": list(doc_summary.values()),
        }

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """
        Retrieve catalog of all uniquely indexed documents and their summary metadata.

        Returns:
            List[Dict[str, Any]]: List of document summaries with document_id, paper_title, chunk_count.
        """
        stats = self.get_collection_stats()
        return stats.get("documents", [])

    def delete_document(self, document_id: str) -> int:
        """
        Deletes all chunks belonging to a specific document ID.
        Ensures unrelated papers remain completely untouched.

        Args:
            document_id (str): Document ID to remove.

        Returns:
            int: Number of deleted chunk records.
        """
        if not document_id or not document_id.strip():
            return 0

        matching = self.collection.get(where={"document_id": document_id})
        matching_ids = matching.get("ids", [])
        deleted_count = len(matching_ids)

        if deleted_count > 0:
            try:
                self.collection.delete(where={"document_id": document_id})
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to delete document '{document_id}' from vector store: {exc}"
                ) from exc

        return deleted_count

    def clear_collection(self) -> None:
        """
        Deletes all records from the current collection.
        """
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to clear collection '{self.collection_name}': {exc}") from exc

    def get_sample_records(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Retrieve a small sample of records for administrative inspection.

        Args:
            limit (int): Maximum records to retrieve. Default: 10.

        Returns:
            List[Dict[str, Any]]: List of sampled chunk records with metadata and text.
        """
        if self.collection.count() == 0:
            return []

        records = self.collection.get(
            limit=limit,
            include=["documents", "metadatas"],
        )

        sample: List[Dict[str, Any]] = []
        ids = records.get("ids", [])
        documents = records.get("documents", [])
        metadatas = records.get("metadatas", [])

        for i in range(len(ids)):
            sample.append(
                {
                    "chunk_id": ids[i],
                    "text": documents[i],
                    "metadata": metadatas[i],
                }
            )

        return sample


# -----------------------------------------------------------------------------
# Module Convenience Factory
# -----------------------------------------------------------------------------
def initialize_vector_store(
    persist_directory: Optional[Union[Path, str]] = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> VectorStore:
    """
    Convenience factory to create and initialize a persistent VectorStore instance.
    """
    return VectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
