"""
Citation and Context Construction Utilities for AI Research Paper Intelligence Platform.

Handles formatting of retrieved passages for LLM context injection, extraction of
deduplicated source citations, intelligent page-range aggregation, and reference rendering.
"""

from typing import Any, Dict, List, Optional, Tuple
import re


def normalize_citation_formatting(text: str) -> str:
    """Normalize LLM citation brackets and non-breaking hyphens for consistent display."""
    if not text:
        return ""
    normalized = text.replace("【", "[").replace("】", "]")
    normalized = normalized.replace("\u2011", "-").replace("\u202f", " ").replace("\u00a0", " ")
    return normalized


def parse_page_numbers(value: Any) -> List[int]:
    """
    Safely extract positive page numbers from ints, ranges ('3-4', '3–5'), lists, or strings.
    Returns sorted unique positive integers, or [] when metadata is missing/invalid.
    """
    if value is None or isinstance(value, bool):
        return []

    pages: set = set()

    def _collect_from_scalar(item: Any) -> None:
        if item is None or isinstance(item, bool):
            return
        if isinstance(item, int):
            if item > 0:
                pages.add(item)
            return
        if isinstance(item, float):
            if item > 0 and item.is_integer():
                pages.add(int(item))
            return

        text = normalize_citation_formatting(str(item)).strip()
        if not text:
            return

        # Expand ranges like '3-5' or '3–5'
        for start_s, end_s in re.findall(r"\b(\d+)\s*[-–—]\s*(\d+)\b", text):
            start_i, end_i = int(start_s), int(end_s)
            if 0 < start_i <= end_i and (end_i - start_i) <= 500:
                pages.update(range(start_i, end_i + 1))

        # Collect standalone numbers outside negative signs
        cleaned = re.sub(r"\b\d+\s*[-–—]\s*\d+\b", " ", text)
        for token in re.findall(r"(?<![-\w])\d+\b", cleaned):
            num = int(token)
            if num > 0:
                pages.add(num)

    if isinstance(value, (list, tuple, set)):
        for elem in value:
            _collect_from_scalar(elem)
    else:
        _collect_from_scalar(value)

    return sorted(pages)


def format_page_ranges(pages: List[int]) -> str:
    """
    Format a collection of page numbers into sorted, deduplicated ranges.

    Examples:
        [3] -> 'Page 3'
        [3, 3, 4] -> 'Pages 3–4'
        [1, 2, 4, 6, 7] -> 'Pages 1–2, 4, 6–7'
        [] -> ''
    """
    clean_pages = sorted({int(p) for p in pages if isinstance(p, int) and not isinstance(p, bool) and p > 0})
    if not clean_pages:
        return ""

    ranges: List[Tuple[int, int]] = []
    start = end = clean_pages[0]
    for p in clean_pages[1:]:
        if p == end + 1:
            end = p
        else:
            ranges.append((start, end))
            start = end = p
    ranges.append((start, end))

    parts = [f"{s}–{e}" if e > s else f"{s}" for s, e in ranges]
    prefix = "Page" if len(clean_pages) == 1 else "Pages"
    return f"{prefix} {', '.join(parts)}"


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
                        for c in pg_chunks[:1]:
                            cid = c.get("chunk_id")
                            if cid and cid not in seen_ids:
                                seen_ids.add(cid)
                                aggregated.append(c)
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
    Extract unique source citations from retrieved chunks, deduplicating by (document_key, page_number).
    Handles missing or invalid page metadata safely without crashing.
    """
    seen: Dict[Tuple[str, Optional[int]], Dict[str, Any]] = {}

    for chunk in retrieved_chunks:
        paper_title = str(chunk.get("paper_title") or "Untitled Paper").strip() or "Untitled Paper"
        doc_id = str(chunk.get("document_id") or "").strip()
        parsed_pages = parse_page_numbers(chunk.get("page_number"))
        page_number: Optional[int] = parsed_pages[0] if parsed_pages else None

        doc_identity = doc_id or paper_title.lower()
        key = (doc_identity, page_number)

        try:
            score = float(chunk.get("similarity_score", 0.0))
        except (TypeError, ValueError):
            score = 0.0

        if key not in seen:
            raw_text = str(chunk.get("text") or "").strip()
            snippet = (raw_text[:200] + "...") if len(raw_text) > 200 else raw_text
            seen[key] = {
                "citation_id": len(seen) + 1,
                "paper_title": paper_title,
                "page_number": page_number,
                "document_id": doc_id,
                "chunk_id": chunk.get("chunk_id", ""),
                "similarity_score": score,
                "snippet": snippet,
            }
        else:
            if score > seen[key]["similarity_score"]:
                seen[key]["similarity_score"] = score
                seen[key]["chunk_id"] = chunk.get("chunk_id", "")
                raw_text = str(chunk.get("text") or "").strip()
                seen[key]["snippet"] = (raw_text[:200] + "...") if len(raw_text) > 200 else raw_text

    return list(seen.values())


def aggregate_source_references(citations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Intelligently aggregate source citations per document:
    - Keeps distinct documents strictly separate (keyed by document_id when available, else normalized title).
    - Removes duplicate page numbers and sorts ascending.
    - Combines consecutive page numbers into en-dash ranges (e.g., Pages 3–4).
    - Keeps non-consecutive pages separate (e.g., Pages 2, 5–6).
    - Handles missing or invalid page metadata safely without inventing numbers.
    """
    if not citations:
        return []

    grouped: Dict[str, Dict[str, Any]] = {}

    for cit in citations:
        if not isinstance(cit, dict):
            continue
        raw_title = str(cit.get("paper_title") or "").strip()
        doc_id = str(cit.get("document_id") or "").strip()
        if not raw_title and not doc_id:
            continue

        display_title = raw_title or f"Document ({doc_id})"
        doc_key = f"id::{doc_id}" if doc_id else f"title::{display_title.lower()}"

        parsed_pages = parse_page_numbers(cit.get("pages") if "pages" in cit else cit.get("page_number"))
        try:
            score = float(cit.get("similarity_score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        snippet = str(cit.get("snippet") or "").strip()

        if doc_key not in grouped:
            grouped[doc_key] = {
                "document_id": doc_id,
                "paper_title": display_title,
                "_pages_set": set(parsed_pages),
                "similarity_score": score,
                "_snippets": [snippet] if snippet else [],
            }
        else:
            entry = grouped[doc_key]
            entry["_pages_set"].update(parsed_pages)
            if score > entry["similarity_score"]:
                entry["similarity_score"] = score
            if snippet and snippet not in entry["_snippets"] and len(entry["_snippets"]) < 3:
                entry["_snippets"].append(snippet)

    aggregated: List[Dict[str, Any]] = []
    for idx, entry in enumerate(grouped.values(), start=1):
        sorted_pages = sorted(entry["_pages_set"])
        page_label = format_page_ranges(sorted_pages)
        aggregated.append(
            {
                "ref_id": idx,
                "document_id": entry["document_id"],
                "paper_title": entry["paper_title"],
                "pages": sorted_pages,
                "page_label": page_label,
                "similarity_score": entry["similarity_score"],
                "snippets": entry["_snippets"],
            }
        )

    return aggregated


def format_aggregated_sources_markdown(citations: List[Dict[str, Any]]) -> str:
    """
    Format aggregated source references as a clean numbered Markdown list:
        1. **Document A** — Pages 3–4
        2. **Document B** — Page 5
    Returns '' when there are no valid citations.
    """
    aggregated = aggregate_source_references(citations)
    if not aggregated:
        return ""

    lines: List[str] = []
    for ref in aggregated:
        title = ref["paper_title"]
        page_label = ref["page_label"]
        if page_label:
            lines.append(f"{ref['ref_id']}. **{title}** — {page_label}")
        else:
            lines.append(f"{ref['ref_id']}. **{title}**")
    return "\n".join(lines)


def format_citations_markdown(citations: List[Dict[str, Any]]) -> str:
    """
    Format a list of citations into a clean Markdown list.
    Preserved for compatibility with existing RAG callers and reports.
    """
    if not citations:
        return "*No verified source citations available.*"

    lines: List[str] = []
    for idx, cite in enumerate(citations, start=1):
        score_pct = cite.get("similarity_score", 0.0) * 100
        page_num = cite.get("page_number")
        page_part = f"Page {page_num}" if page_num else "Page N/A"
        line = (
            f"- **[{idx}] {cite['paper_title']}** — "
            f"{page_part} *(Relevance: {score_pct:.1f}%)*"
        )
        lines.append(line)

    return "\n".join(lines)
