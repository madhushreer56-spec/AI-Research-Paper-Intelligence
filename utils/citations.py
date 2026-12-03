"""
Citation and Context Construction Utilities for AI Research Paper Intelligence Platform.

Handles formatting of retrieved passages for LLM context injection, extraction of
deduplicated source citations, and human-readable academic citation rendering.
"""

from typing import Any, Dict, List, Tuple
import re


def normalize_citation_formatting(text: str) -> str:
    """Normalize LLM citation brackets and non-breaking hyphens for consistent display."""
    if not text:
        return ""
    normalized = text.replace("【", "[").replace("】", "]")
    normalized = normalized.replace("\u2011", "-").replace("\u202f", " ").replace("\u00a0", " ")
    return normalized


def is_reference_chunk(text: str) -> bool:
    """
    Heuristically detect whether a chunk consists primarily of bibliography/reference entries
    so content passages can be prioritized during semantic retrieval.
    """
    if not text:
        return False
    stripped = text.strip()
    lower = stripped.lower()
    # Keep mixed conclusion/reference-start chunks if they discuss substantive findings/future work
    if any(kw in lower[:450] for kw in ("this study also has several limitations", "next work", "will be implemented", "in conclusion")):
        return False
    if stripped.upper().startswith("REFERENCES"):
        return True
    # Count numbered bibliography citations like '[12] Author...'
    bib_entries = re.findall(r"(?:^|\s)\[\d{1,3}\]\s+[A-Z]", stripped)
    if len(bib_entries) >= 3:
        return True
    # High density of 'vol.', 'pp.', 'doi:', 'Available:'
    bib_markers = len(re.findall(r"\b(?:pp\.|vol\.|no\.|doi:|Accessed:|Available:)\b", stripped, re.IGNORECASE))
    if bib_markers >= 4 and len(bib_entries) >= 1:
        return True
    return False


def filter_non_reference_chunks(
    chunks: List[Dict[str, Any]], query: str = ""
) -> List[Dict[str, Any]]:
    """
    Deprioritize pure bibliography/reference chunks unless the query specifically asks
    about references or cited works. Preserves order while placing content chunks first.
    """
    if not chunks:
        return []
    q_lower = query.lower()
    if any(kw in q_lower for kw in ("reference", "bibliography", "cited work", "citation list")):
        return chunks
    content_chunks = [c for c in chunks if not is_reference_chunk(c.get("text", ""))]
    if content_chunks:
        return content_chunks
    return chunks


def collect_broad_paper_chunks(
    retriever: Any,
    document_id: str,
    queries: List[str],
    per_query_k: int = 3,
    max_chunks: int = 12,
) -> List[Dict[str, Any]]:
    """
    Collect representative, non-reference passages spanning the entire paper:
    reserves anchor slots for Abstract/Intro (start) and Conclusion/Limitations (end) FIRST,
    then fills remaining budget with targeted semantic queries.
    Safely degrades when running against mocked retrievers in unit tests.
    """
    aggregated: List[Dict[str, Any]] = []
    seen_ids = set()

    # 1. Reserve page-span anchors from persistent vector store first (if available)
    try:
        vs = getattr(retriever, "vector_store", None)
        get_chunks_fn = getattr(vs, "get_document_chunks", None)
        if callable(get_chunks_fn):
            all_doc_chunks = get_chunks_fn(document_id)
            if isinstance(all_doc_chunks, list) and all_doc_chunks:
                non_ref = [c for c in all_doc_chunks if not is_reference_chunk(c.get("text", ""))]
                pool = non_ref if non_ref else all_doc_chunks
                if pool:
                    pages_seen = sorted({int(c.get("page_number", 1)) for c in pool})
                    anchor_budget = max(2, max_chunks // 2)
                    # Pick 1 chunk from page 1, 1 from middle page, and up to 2 from last 2 non-ref pages
                    anchor_pages: List[int] = []
                    if pages_seen:
                        anchor_pages.append(pages_seen[0])
                        if len(pages_seen) >= 3:
                            anchor_pages.append(pages_seen[len(pages_seen) // 2])
                        for end_pg in pages_seen[-2:]:
                            if end_pg not in anchor_pages:
                                anchor_pages.append(end_pg)
                    for pg in anchor_pages:
                        if len(aggregated) >= anchor_budget:
                            break
                        pg_chunks = [c for c in pool if int(c.get("page_number", 1)) == pg]
                        # Prefer chunks containing explicit limitation/future/abstract signals on end/start pages
                        for c in pg_chunks[:1]:
                            cid = c.get("chunk_id")
                            if cid and cid not in seen_ids:
                                seen_ids.add(cid)
                                aggregated.append(c)
                        # On the last 2 pages, also include any chunk mentioning limitations or next/future work
                        if pg in pages_seen[-2:]:
                            for c in pg_chunks[1:]:
                                if len(aggregated) >= anchor_budget:
                                    break
                                txt_low = c.get("text", "").lower()
                                if any(k in txt_low for k in ("limitation", "future", "next work", "delay", "censor")):
                                    cid = c.get("chunk_id")
                                    if cid and cid not in seen_ids:
                                        seen_ids.add(cid)
                                        aggregated.append(c)
    except Exception:
        pass

    # 2. Fill remaining budget with targeted semantic query results
    for q in queries:
        if len(aggregated) >= max_chunks:
            break
        try:
            sub_chunks = retriever.retrieve(
                query=q,
                top_k=per_query_k,
                document_id=document_id,
            )
        except Exception:
            continue
        if not isinstance(sub_chunks, list):
            continue
        for c in filter_non_reference_chunks(sub_chunks, q):
            if len(aggregated) >= max_chunks:
                break
            cid = c.get("chunk_id") or c.get("text", "")[:40]
            if cid and cid not in seen_ids:
                seen_ids.add(cid)
                aggregated.append(c)

    selected = aggregated[:max_chunks]
    selected.sort(key=lambda c: (int(c.get("page_number", 1)), int(c.get("chunk_index", 1))))
    return selected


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
            raw_text = chunk.get("text", "").strip()
            snippet = (raw_text[:200] + "...") if len(raw_text) > 200 else raw_text
            seen[key] = {
                "citation_id": len(seen) + 1,
                "paper_title": paper_title,
                "page_number": page_number,
                "document_id": chunk.get("document_id", ""),
                "chunk_id": chunk.get("chunk_id", ""),
                "similarity_score": score,
                "snippet": snippet,
            }
        else:
            # Keep the highest similarity score if multiple chunks from the same page matched
            if score > seen[key]["similarity_score"]:
                seen[key]["similarity_score"] = score
                seen[key]["chunk_id"] = chunk.get("chunk_id", "")
                raw_text = chunk.get("text", "").strip()
                seen[key]["snippet"] = (raw_text[:200] + "...") if len(raw_text) > 200 else raw_text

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
