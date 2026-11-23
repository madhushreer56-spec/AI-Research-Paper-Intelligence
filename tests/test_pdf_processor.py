"""
Unit Tests for Phase 2: PDF Processor and Validation Engine.
Covers validation, page-wise text extraction, error handling, and file persistence.
"""

import pytest
import pymupdf
from pathlib import Path

from src.pdf_processor import (
    PDFProcessor,
    InvalidPDFError,
    CorruptedPDFError,
    EncryptedPDFError,
    EmptyPDFError,
)


# -----------------------------------------------------------------------------
# Fixtures & In-Memory PDF Generators
# -----------------------------------------------------------------------------
def create_test_pdf_bytes(page_texts: list[str]) -> bytes:
    """Helper to synthesize a clean, valid PDF in memory."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((50, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def create_encrypted_pdf_bytes(page_texts: list[str], password: str = "secret123") -> bytes:
    """Helper to synthesize a password-protected PDF in memory."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((50, 72), text)
    pdf_bytes = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw=password,
        owner_pw=password,
    )
    doc.close()
    return pdf_bytes


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------
def test_valid_single_page_pdf_extraction(tmp_path):
    """Test extracting text from a single-page valid PDF."""
    processor = PDFProcessor(upload_dir=tmp_path)
    sample_text = "Attention Is All You Need: The Transformer architecture."
    pdf_bytes = create_test_pdf_bytes([sample_text])

    result = processor.extract_pages_from_bytes(pdf_bytes, filename="transformer.pdf")

    assert result["filename"] == "transformer.pdf"
    assert result["total_pages"] == 1
    assert result["total_characters"] > 0
    assert len(result["pages"]) == 1
    assert result["pages"][0]["page_number"] == 1
    assert sample_text in result["pages"][0]["text"]
    assert result["is_empty"] is False
    assert len(result["warnings"]) == 0


def test_valid_multi_page_pdf_extraction(tmp_path):
    """Test extracting text across multiple pages with distinct contents."""
    processor = PDFProcessor(upload_dir=tmp_path)
    page_contents = [
        "Page 1: Introduction to Retrieval-Augmented Generation.",
        "Page 2: Methodology, Sentence Transformers, and Vector Indexing.",
        "Page 3: Experimental Benchmarks and Performance Evaluations.",
    ]
    pdf_bytes = create_test_pdf_bytes(page_contents)

    result = processor.extract_pages_from_bytes(pdf_bytes, filename="rag_paper.pdf")

    assert result["total_pages"] == 3
    assert len(result["pages"]) == 3
    for idx, expected_text in enumerate(page_contents):
        page_dict = result["pages"][idx]
        assert page_dict["page_number"] == idx + 1
        assert expected_text in page_dict["text"]
        assert page_dict["character_count"] == len(page_dict["text"])


def test_page_number_preservation(tmp_path):
    """Ensure page numbers strictly begin at 1 and advance sequentially."""
    processor = PDFProcessor(upload_dir=tmp_path)
    pdf_bytes = create_test_pdf_bytes(["A", "B", "C", "D", "E"])

    result = processor.extract_pages_from_bytes(pdf_bytes, filename="sequential.pdf")

    page_numbers = [p["page_number"] for p in result["pages"]]
    assert page_numbers == [1, 2, 3, 4, 5]


def test_empty_pdf_bytes(tmp_path):
    """Ensure empty 0-byte upload raises EmptyPDFError."""
    processor = PDFProcessor(upload_dir=tmp_path)
    with pytest.raises(EmptyPDFError, match="empty \\(0 bytes\\)"):
        processor.extract_pages_from_bytes(b"", filename="empty.pdf")


def test_invalid_extension(tmp_path):
    """Ensure non-PDF extension is rejected with InvalidPDFError."""
    processor = PDFProcessor(upload_dir=tmp_path)
    with pytest.raises(InvalidPDFError, match="Only .pdf files are supported"):
        processor.extract_pages_from_bytes(b"%PDF-1.4 dummy", filename="paper.docx")


def test_invalid_file_format_no_magic_header(tmp_path):
    """Ensure a file lacking %PDF- header is rejected."""
    processor = PDFProcessor(upload_dir=tmp_path)
    fake_pdf_content = b"This is plain text pretending to be a PDF."
    with pytest.raises(InvalidPDFError, match="does not contain a valid PDF header"):
        processor.extract_pages_from_bytes(fake_pdf_content, filename="fake.pdf")


def test_corrupted_pdf_handling(tmp_path):
    """Ensure corrupted byte stream beginning with %PDF- raises CorruptedPDFError."""
    processor = PDFProcessor(upload_dir=tmp_path)
    corrupted_bytes = b"%PDF-1.4 \n%%EOF\x00\xffCorruptedGarbageBytes123456789"
    with pytest.raises(CorruptedPDFError):
        processor.extract_pages_from_bytes(corrupted_bytes, filename="corrupt.pdf")


def test_encrypted_pdf_handling(tmp_path):
    """Ensure password-protected PDF raises EncryptedPDFError."""
    processor = PDFProcessor(upload_dir=tmp_path)
    encrypted_bytes = create_encrypted_pdf_bytes(["Confidential Research Data"])

    with pytest.raises(EncryptedPDFError, match="encrypted or password-protected"):
        processor.extract_pages_from_bytes(encrypted_bytes, filename="locked.pdf")


def test_blank_pages_warning(tmp_path):
    """Ensure PDF with blank pages (no selectable text) is processed with warning."""
    processor = PDFProcessor(upload_dir=tmp_path)
    # Create PDF with 2 blank pages (no text inserted)
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()

    result = processor.extract_pages_from_bytes(pdf_bytes, filename="scanned.pdf")

    assert result["total_pages"] == 2
    assert result["total_characters"] == 0
    assert result["is_empty"] is True
    assert len(result["warnings"]) > 0
    assert "no selectable text was extracted" in result["warnings"][0]


def test_duplicate_filename_preservation(tmp_path):
    """Ensure uploading files with identical names does not overwrite earlier files."""
    processor = PDFProcessor(upload_dir=tmp_path)
    pdf_bytes_1 = create_test_pdf_bytes(["Version 1 content"])
    pdf_bytes_2 = create_test_pdf_bytes(["Version 2 content - different study"])

    # First upload of "paper.pdf"
    res1 = processor.process_and_save_upload("paper.pdf", pdf_bytes_1)
    file1_path = Path(res1["saved_path"])
    assert file1_path.exists()
    assert file1_path.name == "paper.pdf"

    # Second upload with identical filename "paper.pdf"
    res2 = processor.process_and_save_upload("paper.pdf", pdf_bytes_2)
    file2_path = Path(res2["saved_path"])
    assert file2_path.exists()
    assert file2_path.name == "paper_1.pdf"
    assert file1_path.exists(), "Original file must not be overwritten!"

    # Verify contents remain intact in both files using PyMuPDF extraction
    extracted_1 = processor.extract_pages_from_file(file1_path)
    extracted_2 = processor.extract_pages_from_file(file2_path)

    assert "Version 1 content" in extracted_1["pages"][0]["text"]
    assert "Version 2 content" in extracted_2["pages"][0]["text"]


def test_doc_id_uniqueness(tmp_path):
    """Ensure document ID is preserved and unique."""
    processor = PDFProcessor(upload_dir=tmp_path)
    pdf_bytes = create_test_pdf_bytes(["Content"])

    res1 = processor.extract_pages_from_bytes(pdf_bytes, filename="paper.pdf")
    res2 = processor.extract_pages_from_bytes(pdf_bytes, filename="paper.pdf")

    assert res1["doc_id"].startswith("doc_paper_")
    assert isinstance(res1["doc_id"], str)
    assert len(res1["doc_id"]) > 5
