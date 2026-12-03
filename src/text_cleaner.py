"""
Text Cleaner Module for AI Research Paper Intelligence Platform.

Cleans and normalizes extracted PDF text while preserving scientific notation,
mathematical formulas, code syntax, and academic terminology.
"""

import re
from typing import Any, Dict, List, Optional


def clean_text(text: Optional[str]) -> str:
    """
    Cleans raw text extracted from scientific research PDFs.

    Performs the following non-destructive sanitization steps:
    1. Normalizes line endings (\\r\\n and \\r -> \\n).
    2. Strips unprintable control characters (form feeds, null bytes, etc.)
       while preserving newlines and standard tab characters.
    3. De-hyphenates words broken across line wraps (e.g., 'trans-\\nformer' -> 'transformer').
    4. Condenses redundant horizontal spaces and tabs into a single space per line.
    5. Normalizes excessive consecutive blank lines (maximum 2 newlines for paragraph breaks).
    6. Strips leading and trailing whitespace from the document and individual lines.
    7. Preserves mathematical symbols ($x_i$, \\alpha, \\sum), programming keywords,
       bracket structures, and punctuation.

    Args:
        text (Optional[str]): Raw input string.

    Returns:
        str: Cleaned, normalized string.
    """
    if not text:
        return ""

    # 1. Normalize line breaks to standard Unix format
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Remove unwanted control characters (ASCII 0-31 and 127), except \n (10) and \t (9)
    # Also specifically strip form feed \x0c inserted by PDF extractors
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)

    # 2b. Strip common academic publisher download watermarks (e.g., IEEE Xplore footers)
    cleaned = re.sub(
        r"Authorized licensed use limited to:.*?Restrictions apply\.?",
        "",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # 2c. Normalize non-breaking spaces/hyphens often emitted by PDF extractors
    cleaned = cleaned.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2011", "-")

    # 3. Fix hyphenated word breaks at line ends common in multi-column research papers
    # Matches a word ending with a hyphen, immediately followed by a newline and the rest of the word
    cleaned = re.sub(r"(\b[a-zA-Z]+)-\n\s*([a-zA-Z]+\b)", r"\1\2", cleaned)

    # 4. Clean line by line: condense multiple spaces and strip leading/trailing spaces
    lines = cleaned.split("\n")
    processed_lines: List[str] = []
    for line in lines:
        # Condense repeated horizontal whitespace (spaces and tabs) to a single space
        condensed_line = re.sub(r"[ \t]+", " ", line).strip()
        processed_lines.append(condensed_line)

    cleaned = "\n".join(processed_lines)

    # 5. Condense 3 or more consecutive newlines into 2 (clean paragraph separation)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # 6. Final strip of outer whitespace
    return cleaned.strip()


def clean_page(page_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply text cleaning to a single page extraction dictionary.

    Args:
        page_dict (Dict[str, Any]): Page dict containing 'page_number' and 'text'.

    Returns:
        Dict[str, Any]: Page dict with cleaned text and updated character_count.
    """
    raw_text = page_dict.get("text", "")
    cleaned = clean_text(raw_text)
    return {
        "page_number": page_dict.get("page_number", 1),
        "text": cleaned,
        "character_count": len(cleaned),
    }


def clean_document_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Clean an entire list of page dictionaries extracted from a research paper.

    Args:
        pages (List[Dict[str, Any]]): List of raw page dictionaries.

    Returns:
        List[Dict[str, Any]]: List of cleaned page dictionaries.
    """
    return [clean_page(p) for p in pages]
