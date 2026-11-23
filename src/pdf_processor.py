"""
PDF Processor Module for AI Research Paper Intelligence Platform.

Responsible for:
- PDF format and byte integrity validation
- Detection of corrupted, encrypted, or empty PDFs
- Page-wise text extraction using PyMuPDF (fitz)
- Page numbering preservation (1-based indexing)
- Metadata preservation (document ID, filename, character counts)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import pymupdf

from config.settings import UPLOAD_DIR
from utils.helpers import generate_doc_id, get_unique_filepath


# -----------------------------------------------------------------------------
# Custom Exceptions for Granular Error Handling
# -----------------------------------------------------------------------------
class PDFProcessingError(Exception):
    """Base exception for all PDF processing failures."""
    pass


class InvalidPDFError(PDFProcessingError):
    """Raised when an uploaded file is not a valid PDF or has incorrect format."""
    pass


class CorruptedPDFError(PDFProcessingError):
    """Raised when a PDF file is damaged, unreadable, or corrupted."""
    pass


class EncryptedPDFError(PDFProcessingError):
    """Raised when a PDF is password-protected or encrypted."""
    pass


class EmptyPDFError(PDFProcessingError):
    """Raised when a PDF has 0 bytes or contains no pages."""
    pass


# -----------------------------------------------------------------------------
# PDF Processor Core Engine
# -----------------------------------------------------------------------------
class PDFProcessor:
    """
    Handles PDF validation, safe file persistence, and page-wise text extraction.
    """

    def __init__(self, upload_dir: Optional[Path] = None):
        """
        Initialize the PDFProcessor.

        Args:
            upload_dir (Path, optional): Directory where uploaded PDFs will be saved.
                                         Defaults to config.settings.UPLOAD_DIR.
        """
        self.upload_dir = Path(upload_dir) if upload_dir else UPLOAD_DIR
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def validate_pdf_bytes(self, file_bytes: bytes, filename: str) -> None:
        """
        Validate PDF bytes for emptiness, header integrity, encryption, and readability.

        Args:
            file_bytes (bytes): Raw binary content of the uploaded file.
            filename (str): Name of the file for reporting in errors.

        Raises:
            EmptyPDFError: If file is 0 bytes or has 0 pages.
            InvalidPDFError: If file lacks PDF magic header or has non-pdf extension.
            EncryptedPDFError: If file is password protected.
            CorruptedPDFError: If PyMuPDF fails to parse the document stream.
        """
        # 1. Check file extension
        if not filename.lower().endswith(".pdf"):
            raise InvalidPDFError(
                f"Invalid file extension for '{filename}'. Only .pdf files are supported."
            )

        # 2. Check for empty byte stream
        if not file_bytes or len(file_bytes) == 0:
            raise EmptyPDFError(f"Uploaded file '{filename}' is empty (0 bytes).")

        # 3. Check for PDF magic header (%PDF-)
        # The header is typically in the first 1024 bytes of a valid PDF
        if b"%PDF-" not in file_bytes[:1024]:
            raise InvalidPDFError(
                f"File '{filename}' does not contain a valid PDF header (%PDF-)."
            )

        # 4. Attempt to open stream with PyMuPDF
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise CorruptedPDFError(
                f"Unable to parse '{filename}'. The PDF structure is corrupted or damaged: {exc}"
            ) from exc

        try:
            # 5. Check if password-protected / encrypted
            if doc.is_encrypted or doc.needs_pass:
                raise EncryptedPDFError(
                    f"Document '{filename}' is encrypted or password-protected. "
                    "Please upload an unlocked PDF."
                )

            # 6. Check for zero-page document
            if doc.page_count == 0:
                raise EmptyPDFError(f"PDF document '{filename}' contains 0 pages.")
        finally:
            doc.close()

    def extract_pages_from_bytes(
        self, file_bytes: bytes, filename: str, doc_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Validate and extract page-by-page text from raw PDF bytes.

        Args:
            file_bytes (bytes): Raw file bytes.
            filename (str): Original filename.
            doc_id (str, optional): Unique document identifier. Auto-generated if None.

        Returns:
            Dict[str, Any]: Structured dictionary with page-level text and metadata.
        """
        # Validate integrity first
        self.validate_pdf_bytes(file_bytes, filename)

        if not doc_id:
            doc_id = generate_doc_id(filename, file_bytes)

        pages: List[Dict[str, Any]] = []
        warnings: List[str] = []

        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            total_pages = doc.page_count

            for page_index in range(total_pages):
                page = doc[page_index]
                # Page numbers must start from 1 for human and academic citations
                page_number = page_index + 1
                page_text = page.get_text("text")

                pages.append(
                    {
                        "page_number": page_number,
                        "text": page_text,
                        "character_count": len(page_text),
                    }
                )
        except (InvalidPDFError, EncryptedPDFError, EmptyPDFError):
            raise
        except Exception as exc:
            raise CorruptedPDFError(
                f"Error extracting text from '{filename}': {exc}"
            ) from exc
        finally:
            if "doc" in locals() and doc:
                doc.close()

        total_characters = sum(p["character_count"] for p in pages)
        is_empty_text = (total_characters == 0)

        if is_empty_text:
            warnings.append(
                f"Document '{filename}' has {total_pages} page(s) but no selectable text was extracted. "
                "It may contain scanned images or rasterized pages."
            )

        return {
            "doc_id": doc_id,
            "filename": filename,
            "total_pages": total_pages,
            "total_characters": total_characters,
            "pages": pages,
            "is_empty": is_empty_text,
            "warnings": warnings,
        }

    def process_and_save_upload(
        self, filename: str, file_bytes: bytes
    ) -> Dict[str, Any]:
        """
        Validates, saves the uploaded PDF to disk (avoiding filename collisions),
        and extracts page-wise text.

        Args:
            filename (str): Desired original filename.
            file_bytes (bytes): Raw PDF bytes.

        Returns:
            Dict[str, Any]: Full extraction result with 'saved_path' included.
        """
        # 1. Validate & extract in-memory first to avoid writing bad files to disk
        result = self.extract_pages_from_bytes(file_bytes, filename)

        # 2. Get safe, non-colliding destination path
        target_path = get_unique_filepath(self.upload_dir, filename)

        # 3. Write bytes to disk
        target_path.write_bytes(file_bytes)

        # 4. Attach saved path information
        result["saved_path"] = str(target_path)
        result["stored_filename"] = target_path.name

        return result

    def extract_pages_from_file(
        self, file_path: Path | str, doc_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extract page text from an already saved PDF file on disk.

        Args:
            file_path (Path | str): Path to the existing PDF.
            doc_id (str, optional): Custom document ID if desired.

        Returns:
            Dict[str, Any]: Structured extraction result.
        """
        path_obj = Path(file_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_bytes = path_obj.read_bytes()
        result = self.extract_pages_from_bytes(file_bytes, path_obj.name, doc_id)
        result["saved_path"] = str(path_obj)
        result["stored_filename"] = path_obj.name
        return result
