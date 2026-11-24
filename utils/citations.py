"""
Citation and Context Construction Utilities for AI Research Paper Intelligence Platform.

Handles formatting of retrieved passages for LLM context injection, extraction of
deduplicated source citations, and human-readable academic citation rendering.
"""

from typing import Any, Dict, List, Tuple


def build_rag_context(retrieved_chunks: List[Dict[str, Any]]) -> str:
    """
    Format a ranked list of retrieved passages into a structured context block for LLM prompts.

    Args:
        retrieved_chunks (List[Dict[str, Any]]): Ranked chunks from Retriever.

    Returns:
        str: Formatted context string with numbered passages and source attribution headers.
    """
    if not retrieved_chunks:
        return "[No supporting passages found in uploaded documents]"

    context_segments: List[str] = []

    for idx, chunk in enumerate(retrieved_chunks, start=1):
        paper_title = chunk.get("paper_title", "Untitled Paper")
        page_number = chunk.get("page_number", 1)
        chunk_index = chunk.get("chunk_index", 1)
        text = chunk.get("text", "").strip()

        segment = (
            f"--- [Passage {idx}] ---\n"
            f"Source Document: {paper_title}\n"
            f"Page Number: {page_number} (Chunk #{chunk_index})\n"
            f"Content:\n{text}\n"
        )
        context_segments.append(segment)

    return "\n".join(context_segments)


def extract_citations(retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract unique source citations from retrieved chunks, deduplicating by (paper_title, page_number).

    Args:
        retrieved_chunks (List[Dict[str, Any]]): Retrieved chunks.

    Returns:
        List[Dict[str, Any]]: Deduplicated citations with paper title, page number, and highest similarity score.
    """
    seen: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for chunk in retrieved_chunks:
        paper_title = chunk.get("paper_title", "Untitled Paper")
        page_number = int(chunk.get("page_number", 1))
        key = (paper_title, page_number)

        score = float(chunk.get("similarity_score", 0.0))

        if key not in seen:
            seen[key] = {
                "paper_title": paper_title,
                "page_number": page_number,
                "document_id": chunk.get("document_id", ""),
                "chunk_id": chunk.get("chunk_id", ""),
                "similarity_score": score,
            }
        else:
            # Keep the highest similarity score if multiple chunks from the same page matched
            if score > seen[key]["similarity_score"]:
                seen[key]["similarity_score"] = score
                seen[key]["chunk_id"] = chunk.get("chunk_id", "")

    return list(seen.values())


def format_citations_markdown(citations: List[Dict[str, Any]]) -> str:
    """
    Format a list of citations into a clean Markdown list.

    Args:
        citations (List[Dict[str, Any]]): Extracted citations.

    Returns:
        str: Formatted Markdown string.
    """
    if not citations:
        return "*No verified source citations available.*"

    lines: List[str] = []
    for idx, cite in enumerate(citations, start=1):
        score_pct = cite.get("similarity_score", 0.0) * 100
        line = (
            f"- **[{idx}] {cite['paper_title']}** — "
            f"Page {cite['page_number']} *(Relevance: {score_pct:.1f}%)*"
        )
        lines.append(line)

    return "\n".join(lines)
