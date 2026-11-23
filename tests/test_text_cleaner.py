"""
Unit Tests for Phase 3: Text Cleaner Module.
Tests whitespace normalization, line break sanitation, control character removal,
and preservation of mathematical and scientific notation.
"""

from src.text_cleaner import clean_text, clean_page, clean_document_pages


def test_extra_whitespace_removal():
    """Ensure excessive spaces and tabs within lines are condensed."""
    raw = "The    transformer    model   uses    multi-head  attention."
    expected = "The transformer model uses multi-head attention."
    assert clean_text(raw) == expected


def test_line_break_normalization():
    """Ensure Windows (CRLF) and Mac (CR) line endings are normalized to Unix (LF)."""
    raw = "Line 1\r\nLine 2\rLine 3\nLine 4"
    expected = "Line 1\nLine 2\nLine 3\nLine 4"
    assert clean_text(raw) == expected


def test_consecutive_blank_lines_reduction():
    """Ensure 3+ consecutive newlines are condensed to 2 for clean paragraph separation."""
    raw = "Paragraph 1\n\n\n\n\nParagraph 2\n\n\nParagraph 3"
    expected = "Paragraph 1\n\nParagraph 2\n\nParagraph 3"
    assert clean_text(raw) == expected


def test_control_character_removal():
    """Ensure null bytes, form feeds, and non-printable control codes are stripped."""
    raw = "Page 1 text\x0c\x00\x08 with control chars."
    expected = "Page 1 text with control chars."
    assert clean_text(raw) == expected


def test_hyphenated_line_break_repair():
    """Ensure words split across line breaks by hyphens are rejoined correctly."""
    raw = "We propose an archi-\ntecture based on trans-\n  formers."
    expected = "We propose an architecture based on transformers."
    assert clean_text(raw) == expected


def test_preserves_compound_hyphenated_terms():
    """Ensure standard hyphenated words without line-breaks remain intact."""
    raw = "We use state-of-the-art k-means clustering and end-to-end training."
    assert clean_text(raw) == raw


def test_preserves_mathematical_notation():
    """Ensure mathematical expressions, symbols, and formulas are fully preserved."""
    raw = "Loss = \\sum_{i=1}^N (y_i - \\hat{y}_i)^2 where \\alpha \\ge 0.05 and O(N \\log N)."
    assert clean_text(raw) == raw


def test_preserves_code_and_programming_syntax():
    """Ensure code tokens, signatures, and programming terms are preserved."""
    raw = "We define def forward(x: torch.Tensor) -> torch.Tensor: with model.eval() and loss.backward()."
    assert clean_text(raw) == raw


def test_empty_and_whitespace_only_text():
    """Ensure empty string or None returns empty string without error."""
    assert clean_text("") == ""
    assert clean_text(None) == ""
    assert clean_text("   \n\n\t  ") == ""


def test_clean_page_structure():
    """Ensure clean_page updates text and character count properly."""
    page = {"page_number": 2, "text": "   Sample    text.  "}
    cleaned = clean_page(page)
    assert cleaned["page_number"] == 2
    assert cleaned["text"] == "Sample text."
    assert cleaned["character_count"] == len("Sample text.")


def test_clean_document_pages():
    """Ensure clean_document_pages processes a list of page dicts."""
    pages = [
        {"page_number": 1, "text": "Page   1 text."},
        {"page_number": 2, "text": "Page   2\r\ntext."},
    ]
    cleaned_pages = clean_document_pages(pages)
    assert len(cleaned_pages) == 2
    assert cleaned_pages[0]["text"] == "Page 1 text."
    assert cleaned_pages[1]["text"] == "Page 2\ntext."
