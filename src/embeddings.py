"""
Embedding Generation Module for AI Research Paper Intelligence Platform.

Converts text chunks into dense 384-dimensional numerical vector representations
using Sentence Transformers (all-MiniLM-L6-v2).
"""

from typing import Any, Dict, List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import EMBEDDING_MODEL_NAME


# -----------------------------------------------------------------------------
# Custom Exceptions for Embedding Pipeline
# -----------------------------------------------------------------------------
class EmbeddingError(Exception):
    """Base exception for all embedding generation errors."""
    pass


class ModelLoadError(EmbeddingError):
    """Raised when the Sentence Transformer model fails to load."""
    pass


class InvalidInputError(EmbeddingError):
    """Raised when input text or chunk data is invalid."""
    pass


# -----------------------------------------------------------------------------
# Embedding Service Engine
# -----------------------------------------------------------------------------
class EmbeddingService:
    """
    Manages Sentence Transformer model loading, batch vectorization,
    and metadata-preserving embedding generation.
    """

    # Class-level model cache to ensure models are loaded once and reused across instances
    _loaded_models: Dict[str, SentenceTransformer] = {}

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        """
        Initialize the EmbeddingService.

        Args:
            model_name (str): Hugging Face model identifier.
                              Defaults to config.settings.EMBEDDING_MODEL_NAME ('all-MiniLM-L6-v2').
        """
        self.model_name = model_name
        self._dimension: Optional[int] = None

    def load_model(self) -> SentenceTransformer:
        """
        Loads the Sentence Transformer model using a singleton cache pattern.

        Attempts to load from the local offline cache first to avoid unnecessary
        network roundtrips and timeouts, falling back to download if not cached.

        Returns:
            SentenceTransformer: The loaded model instance.

        Raises:
            ModelLoadError: If the model cannot be found or loaded.
        """
        if self.model_name in self._loaded_models:
            return self._loaded_models[self.model_name]

        model = None
        # Attempt 1: Try local cache first for instant offline loading
        try:
            model = SentenceTransformer(self.model_name, local_files_only=True)
        except Exception:
            # Attempt 2: Download or resolve from Hugging Face Hub
            try:
                model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load Sentence Transformer model '{self.model_name}'. "
                    f"Check internet connection or model name. Error: {exc}"
                ) from exc

        # Cache instance for subsequent calls
        self._loaded_models[self.model_name] = model
        return model

    @property
    def dimension(self) -> int:
        """
        Returns the embedding dimension of the model (384 for all-MiniLM-L6-v2).
        """
        if self._dimension is None:
            model = self.load_model()
            # Compatible with both modern and older sentence-transformers versions
            if hasattr(model, "get_embedding_dimension"):
                self._dimension = model.get_embedding_dimension()
            else:
                self._dimension = model.get_sentence_embedding_dimension()
        return self._dimension

    def generate_embeddings(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Generates numerical vector embeddings for a list of text strings.

        Why Normalized Embeddings:
        When embeddings are L2-normalized (magnitude = 1), cosine similarity
        simplifies directly to a dot product:
            cos(u, v) = (u . v) / (||u|| * ||v||) = u . v
        This makes similarity computation substantially faster and guarantees
        monotonicity with Euclidean distance in vector databases like ChromaDB.

        Args:
            texts (List[str]): Input strings to vectorize.
            batch_size (int): Number of passages encoded per forward pass. Default: 32.
            normalize (bool): Whether to L2-normalize vectors to unit length. Default: True.

        Returns:
            np.ndarray: 2D NumPy array with shape (N, dimension) and dtype float32.

        Raises:
            EmbeddingError: If generation produces NaN or infinite values.
        """
        if not texts:
            # Return empty 2D array with appropriate dimension shape
            return np.empty((0, self.dimension), dtype=np.float32)

        model = self.load_model()

        try:
            raw_embeddings = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise EmbeddingError(f"Error during embedding generation: {exc}") from exc

        embeddings = np.asarray(raw_embeddings, dtype=np.float32)

        # Numerical safety check: verify all values are finite (no NaNs or Infs)
        if not np.isfinite(embeddings).all():
            raise EmbeddingError(
                "Generated embeddings contain non-finite numbers (NaN or Inf)."
            )

        return embeddings

    def generate_batch_embeddings(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """Alias for generate_embeddings to support batch vectorization."""
        return self.generate_embeddings(texts=texts, batch_size=batch_size, normalize=normalize)

    def embed_query(self, query: str, normalize: bool = True) -> List[float]:
        """
        Vectorize a single user question or query string.

        Args:
            query (str): The search query text.
            normalize (bool): Whether to normalize the vector. Default: True.

        Returns:
            List[float]: 1D list of 384 floating point numbers.
        """
        if not query or not query.strip():
            raise InvalidInputError("Query string cannot be empty or whitespace.")

        embeddings = self.generate_embeddings([query.strip()], batch_size=1, normalize=normalize)
        return embeddings[0].tolist()

    def embed_chunks(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Generates embeddings for a collection of chunk dictionaries from Phase 3,
        attaching the vector to each chunk while preserving all original metadata.

        Preserved Metadata Fields:
        - chunk_id
        - document_id
        - paper_title
        - page_number
        - chunk_index
        - text
        - character_count
        - embedding (New: list of 384 floats)
        - embedding_dim (New: 384)

        Args:
            chunks (List[Dict[str, Any]]): List of chunk dictionaries.
            batch_size (int): Batch size for vector inference. Default: 32.
            normalize (bool): Whether to L2-normalize. Default: True.

        Returns:
            List[Dict[str, Any]]: Metadata-preserved chunks with embedded vectors.
        """
        if not chunks:
            return []

        texts = [c.get("text", "") for c in chunks]
        embeddings = self.generate_embeddings(texts, batch_size=batch_size, normalize=normalize)

        enriched_chunks: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            # Create a copy to prevent mutation of the original dictionary
            chunk_copy = dict(chunk)
            chunk_copy["embedding"] = embeddings[idx].tolist()
            chunk_copy["embedding_dim"] = self.dimension
            enriched_chunks.append(chunk_copy)

        return enriched_chunks
