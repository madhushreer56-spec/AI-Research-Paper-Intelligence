"""
Automatic Document Management & Ingestion Service.

Orchestrates the entire PDF ingestion pipeline behind the scenes:
validation -> extraction -> cleaning -> chunking -> embedding -> ChromaDB storage.
Provides clean user status notifications and handles PDF edge cases gracefully.
"""

from typing import Any, Callable, Dict, List, Optional
from pathlib import Path

from config.settings import CHUNK_OVERLAP, CHUNK_SIZE
from src.embeddings import EmbeddingService
from src.pdf_processor import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    InvalidPDFError,
    PDFProcessingError,
    PDFProcessor,
)
from src.text_chunker import TextChunker
from src.text_cleaner import clean_text
from src.vector_store import VectorStore


class ScannedPDFError(PDFProcessingError):
    """Raised when a PDF contains page images but no selectable text (scanned document)."""
    pass


class DocumentManager:
    """Manages automatic end-to-end document processing for ResearchMate AI."""

    def __init__(
        self,
        pdf_processor: Optional[PDFProcessor] = None,
        text_chunker: Optional[TextChunker] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        self.processor = pdf_processor or PDFProcessor()
        self.chunker = text_chunker or TextChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()

    def ingest_pdf(
        self,
        filename: str,
        file_bytes: bytes,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, Any]:
        """
        Ingest a PDF research paper end-to-end with status callbacks.

        Pipeline:
        1. Upload & Validate
        2. Extract & Clean text
        3. Semantic chunking
        4. Vectorize & Index in ChromaDB
        5. Ready for conversational research
        """
        def report(msg: str, progress: float):
            if progress_callback:
                progress_callback(msg, progress)

        report("Uploading document...", 0.15)

        # Step 1: Extraction & Saving
        report("Processing research paper...", 0.35)
        try:
            extraction_result = self.processor.process_and_save_upload(
                filename=filename,
                file_bytes=file_bytes,
            )
        except EncryptedPDFError as exc:
            raise EncryptedPDFError(
                "This document is password-protected or encrypted. Please upload an unlocked PDF."
            ) from exc
        except (InvalidPDFError, EmptyPDFError, CorruptedPDFError) as exc:
            raise exc
        except Exception as exc:
            raise PDFProcessingError(f"Unable to process '{filename}': {str(exc)}") from exc

        # Check for scanned PDF without text layer
        if extraction_result.get("is_empty", False) or extraction_result.get("total_characters", 0) == 0:
            raise ScannedPDFError(
                f"'{filename}' appears to be a scanned document or image without a selectable text layer. "
                "OCR (Optical Character Recognition) is not currently supported. "
                "Please upload a digital PDF with selectable text."
            )

        doc_id = extraction_result["doc_id"]
        raw_pages = extraction_result["pages"]

        # Step 2: Clean page texts while preserving page metadata
        cleaned_pages = []
        for page in raw_pages:
            cleaned_text = clean_text(page.get("raw_text", ""))
            cleaned_pages.append({
                "page_number": page["page_number"],
                "text": cleaned_text,
                "char_count": len(cleaned_text),
            })

        # Step 3: Chunking
        report("Preparing document for AI analysis...", 0.60)
        chunks = self.chunker.chunk_pages(
            pages=cleaned_pages,
            document_id=doc_id,
            paper_title=filename,
        )

        if not chunks:
            raise EmptyPDFError(f"No usable text segments could be formed from '{filename}'.")

        # Step 4: Embedding generation
        report("Preparing document for AI analysis...", 0.80)
        texts_to_embed = [c["text"] for c in chunks]
        embeddings = self.embedding_service.generate_batch_embeddings(texts_to_embed)

        # Step 5: Store in ChromaDB
        for chunk, emb in zip(chunks, embeddings):
            chunk["embedding"] = emb
            chunk["document_id"] = doc_id
            chunk["paper_title"] = filename
        self.vector_store.add_chunks(chunks)

        report("Your research paper is ready!", 1.0)

        return {
            "document_id": doc_id,
            "paper_title": filename,
            "total_pages": extraction_result.get("total_pages", len(cleaned_pages)),
            "total_characters": extraction_result.get("total_characters", 0),
            "total_chunks": len(chunks),
            "status": "ready",
            "pdf_path": extraction_result.get("file_path"),
        }

    def delete_paper(self, doc_id: str) -> bool:
        """Completely remove a paper from ChromaDB and local disk."""
        db_deleted = self.vector_store.delete_document(doc_id)
        file_deleted = self.processor.delete_upload(doc_id)
        return bool(db_deleted or file_deleted)

    def get_indexed_papers(self) -> List[Dict[str, Any]]:
        """Return the catalog of currently indexed research papers."""
        return self.vector_store.get_all_documents()
