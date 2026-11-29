"""
Text Chunker Module for AI Research Paper Intelligence Platform.

Implements a sliding-window chunking engine designed for scientific literature.
Enforces page-level isolation to ensure precise citation tracking.
"""

from typing import Any, Dict, List, Optional
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP
from src.text_cleaner import clean_text


class TextChunker:
    """
    Splits cleaned text into overlapping segments with comprehensive metadata.
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ):
        """
        Initialize the TextChunker.

        Args:
            chunk_size (int): Maximum target character count per chunk.
                              Defaults to settings.CHUNK_SIZE (500).
            chunk_overlap (int): Number of overlapping characters between consecutive chunks.
                                Defaults to settings.CHUNK_OVERLAP (100).
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size ({chunk_size}) must be greater than zero.")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text_into_chunks(
        self,
        text: str,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> List[str]:
        """
        Divide a continuous string into overlapping chunks using a sliding window.

        Snaps to natural word boundaries where feasible to prevent cutting words in half.

        Args:
            text (str): Input text string to chunk.
            chunk_size (Optional[int]): Override default chunk size.
            chunk_overlap (Optional[int]): Override default overlap.

        Returns:
            List[str]: List of non-empty text chunk strings.
        """
        size = chunk_size if chunk_size is not None else self.chunk_size
        overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap

        # Clean outer whitespace first
        cleaned = text.strip()
        if not cleaned:
            return []

        # Short text optimization: fits entirely inside one chunk
        if len(cleaned) <= size:
            return [cleaned]

        chunks: List[str] = []
        start = 0
        text_len = len(cleaned)

        while start < text_len:
            # Candidate end index for current window
            end = min(start + size, text_len)

            # Snap end to word boundary if not at the very end of text
            if end < text_len:
                # Look back for nearest whitespace between (start + overlap) and end
                last_space = cleaned.rfind(" ", start + overlap, end)
                if last_space != -1:
                    end = last_space

            chunk_str = cleaned[start:end].strip()
            if chunk_str:
                chunks.append(chunk_str)

            # Termination condition: reached the end of text
            if end >= text_len:
                break

            prev_start = start
            # Target start for next chunk: step backwards by overlap from current end
            target_start = max(start + 1, end - overlap)

            # Snap target_start forward to next space to avoid severed leading word
            next_space = cleaned.find(" ", target_start, end)
            if next_space != -1 and next_space < end:
                start = next_space + 1
            else:
                start = target_start

            # Guard against infinite loop in degenerate whitespace-free strings
            if start <= prev_start:
                start = prev_start + 1

        return chunks

    def chunk_page(
        self,
        page_dict: Dict[str, Any],
        document_id: str,
        paper_title: str,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Chunks text for an individual page, preserving page metadata.

        Args:
            page_dict (Dict[str, Any]): Page dict containing 'page_number' and 'text'.
            document_id (str): Unique document identifier.
            paper_title (str): Title or filename of the paper.
            chunk_size (Optional[int]): Optional chunk size override.
            chunk_overlap (Optional[int]): Optional overlap override.

        Returns:
            List[Dict[str, Any]]: List of structured chunk dictionaries.
        """
        raw_text = page_dict.get("text", "")
        cleaned_text = clean_text(raw_text)
        page_number = page_dict.get("page_number", 1)

        raw_chunks = self.split_text_into_chunks(
            cleaned_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        structured_chunks: List[Dict[str, Any]] = []
        for idx, chunk_str in enumerate(raw_chunks, start=1):
            chunk_id = f"{document_id}_p{page_number}_c{idx}"
            structured_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "paper_title": paper_title,
                    "page_number": page_number,
                    "chunk_index": idx,
                    "text": chunk_str,
                    "character_count": len(chunk_str),
                }
            )

        return structured_chunks

    def chunk_pages(
        self,
        pages: List[Dict[str, Any]],
        document_id: str,
        paper_title: str,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Processes a list of page extraction dictionaries by chunking each page
        independently to maintain strict page citation isolation.

        Args:
            pages (List[Dict[str, Any]]): List of page dictionaries.
            document_id (str): Unique document identifier.
            paper_title (str): Title or filename of the paper.
            chunk_size (Optional[int]): Optional chunk size override.
            chunk_overlap (Optional[int]): Optional overlap override.

        Returns:
            List[Dict[str, Any]]: Complete list of all chunks across all pages.
        """
        all_chunks: List[Dict[str, Any]] = []
        for page in pages:
            page_chunks = self.chunk_page(
                page_dict=page,
                document_id=document_id,
                paper_title=paper_title,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            all_chunks.extend(page_chunks)
        return all_chunks

    def chunk_document(
        self,
        doc_data: Dict[str, Any],
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Processes an entire document extraction result by cleaning and chunking
        each page independently to preserve accurate page citations.

        Args:
            doc_data (Dict[str, Any]): Extraction result from PDFProcessor.
            chunk_size (Optional[int]): Optional chunk size override.
            chunk_overlap (Optional[int]): Optional overlap override.

        Returns:
            List[Dict[str, Any]]: Complete list of all chunks across all pages.
        """
        doc_id = doc_data.get("doc_id", "doc_unknown")
        paper_title = doc_data.get("filename", "Untitled Paper")
        pages = doc_data.get("pages", [])

        return self.chunk_pages(
            pages=pages,
            document_id=doc_id,
            paper_title=paper_title,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
