"""
Clean Answer Formatting, Unavailable-Info Filtering, and Copy-Ready Export Utilities.

Ensures AI-generated answers remain clean, readable, and copy-ready for word processors
while keeping source traceability decoupled in a separate Sources & References section.
"""

import html
import re
from typing import Any, Dict, List

from utils.citations import normalize_citation_formatting

_REDUNDANT_MISSING_PATTERNS = [
    r"not explicitly stated(?: in (?:the )?(?:analyzed |retrieved )?(?:passages|paper|papers|literature|document|text)(?: of (?:this |the )?(?:paper|papers|literature|document|text))?)?\.?",
    r"not explicitly (?:covered|discussed|mentioned)(?: in (?:the )?(?:analyzed |retrieved )?(?:literature|passages|paper|papers|document|text))?\.?",
    r"(?:the )?(?:paper|papers|authors|document) (?:does|do) not (?:explicitly )?(?:mention|state|report|provide|specify) (?:this|these|any)(?: information| details)?\.?",
    r"this information is (?:currently )?(?:unavailable|not available|missing)(?: in the (?:paper|retrieved passages))?\.?",
    r"no (?:relevant )?information (?:was |is )?found(?: in the (?:paper|retrieved passages))?\.?",
    r"none explicitly stated\.?",
]

_REDUNDANT_MISSING_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:" + "|".join(_REDUNDANT_MISSING_PATTERNS) + r")\s*$",
    re.IGNORECASE,
)

# Inline bracket citations containing explicit PDF filenames or Page numbers (never Markdown links `[txt](url)`).
_INLINE_CITATION_BRACKET_RE = re.compile(
    r"\s*\[(?:"
    r"[^\[\]\n]*?\.pdf(?:\s*,\s*[^\[\]\n]*)?"
    r"|[^\[\]\n]*?,\s*Pages?\s*\d+(?:\s*[-–—,]\s*\d+)*(?:\s*,\s*Pages?\s*\d+)*"
    r"|Pages?\s*\d+(?:\s*[-–—,]\s*\d+)*(?:\s*,\s*Pages?\s*\d+)*"
    r"|Passage\s*\d+"
    r")\](?!\()",
    re.IGNORECASE,
)

_TRAILING_CITATIONS_HEADING_RE = re.compile(
    r"(?:\n+|\A)[ \t]*(?:#{1,4}[ \t]*|\*\*)?(?:\d+\.\s*)?(?:📚\s*)?(?:Verified Source Citations|Sources\s*&\s*References|Verifiable References(?:\s*&\s*Source Citations)?)\b(?:\*\*)?:?[ \t]*\n[\s\S]*\Z",
    re.IGNORECASE,
)

_INTERNAL_DOC_ID_RE = re.compile(r"\s*\(ID:\s*doc_[A-Za-z0-9_]+\)")

_ESSENTIAL_MISSING_QUERY_KEYWORDS = (
    "mentioned",
    "does the paper",
    "do the papers",
    "is there any",
    "did the authors report",
    "is it stated",
    "whether the paper",
    "publication year",
    "unavailable",
    "missing",
    "not in the paper",
)


def is_redundant_missing_statement(text: str) -> bool:
    """Return True if text is solely a generic missing-information placeholder."""
    if not text or not str(text).strip():
        return True
    cleaned = str(text).strip().strip("*_`—-")
    if not cleaned:
        return True
    return bool(_REDUNDANT_MISSING_LINE_RE.match(cleaned))


def should_preserve_missing_notice(query: str = "", has_context: bool = True) -> bool:
    """
    Determine whether an unavailability explanation is essential rather than redundant filler.
    """
    if not has_context:
        return True
    q_low = (query or "").lower()
    return any(kw in q_low for kw in _ESSENTIAL_MISSING_QUERY_KEYWORDS)


def _strip_empty_subsections(markdown_text: str) -> str:
    """Remove H3/H4 subsections whose entire body is empty or only whitespace/dividers."""
    lines = markdown_text.splitlines()
    blocks: List[Dict[str, Any]] = []
    current_header = None
    current_level = 0
    current_body: List[str] = []

    for line in lines:
        hdr = re.match(r"^(#{2,4})\s+(.+?)\s*$", line)
        if hdr:
            if current_header is not None or current_body:
                blocks.append({"header": current_header, "level": current_level, "body": current_body})
            current_header = line
            current_level = len(hdr.group(1))
            current_body = []
        else:
            current_body.append(line)

    if current_header is not None or current_body:
        blocks.append({"header": current_header, "level": current_level, "body": current_body})

    kept_lines: List[str] = []
    for idx, blk in enumerate(blocks):
        hdr_line = blk["header"]
        body_lines = blk["body"]
        meaningful_body = [
            b for b in body_lines if b.strip() and b.strip() not in ("---", "***")
        ]

        if hdr_line is None:
            kept_lines.extend(body_lines)
            continue

        # Keep parent H2/H3 headers if immediately followed by a non-empty child subheading
        has_child = (
            idx + 1 < len(blocks)
            and blocks[idx + 1]["level"] > blk["level"]
            and any(b.strip() for b in blocks[idx + 1]["body"])
        )
        if meaningful_body or has_child:
            kept_lines.append(hdr_line)
            kept_lines.extend(body_lines)

    return "\n".join(kept_lines)


def clean_answer_markdown(
    text: str,
    *,
    preserve_missing_notice: bool = False,
    strip_inline_file_citations: bool = True,
) -> str:
    """
    Clean raw LLM/report Markdown for user display and clipboard export:
    - Removes trailing embedded citation sections so Sources & References stays separate.
    - Optionally strips repetitive inline `[Filename.pdf, Page X]` tags and internal IDs.
    - Optionally omits redundant missing-information boilerplate lines and empty sections.
    - Preserves headings, lists, tables, and natural paragraph spacing.
    """
    if not text:
        return ""

    cleaned = normalize_citation_formatting(text)
    cleaned = _TRAILING_CITATIONS_HEADING_RE.sub("", cleaned)
    cleaned = _INTERNAL_DOC_ID_RE.sub("", cleaned)

    if strip_inline_file_citations:
        cleaned = _INLINE_CITATION_BRACKET_RE.sub("", cleaned)
        # Fix accidental spaces before punctuation after bracket removal
        cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
        # Collapse double spaces inside lines while preserving leading indentation
        cleaned_lines = []
        for ln in cleaned.splitlines():
            lead_match = re.match(r"^([ \t]*)(.*)$", ln)
            if lead_match:
                lead, rest = lead_match.groups()
                rest = re.sub(r" {2,}", " ", rest).rstrip()
                cleaned_lines.append(f"{lead}{rest}")
            else:
                cleaned_lines.append(ln.rstrip())
        cleaned = "\n".join(cleaned_lines)

    if not preserve_missing_notice:
        filtered_lines: List[str] = []
        for ln in cleaned.splitlines():
            if _REDUNDANT_MISSING_LINE_RE.match(ln):
                continue
            # Also handle "- **Field**: Not explicitly stated in the paper." lines
            kv_match = re.match(r"^\s*[-*•]\s*(?:\*\*[^*]+\*\*|[^:]+)\s*:\s*(.+)$", ln)
            if kv_match and is_redundant_missing_statement(kv_match.group(1)):
                continue
            filtered_lines.append(ln)
        cleaned = "\n".join(filtered_lines)
        cleaned = _strip_empty_subsections(cleaned)

    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_summary_for_display(title: str, sum_res: Dict[str, Any]) -> str:
    """
    Format a PaperSummarizer output dictionary cleanly:
    - Omits optional dimensions lacking content instead of repeating disclaimers.
    - Strips repetitive inline citation tags cleanly.
    """
    overall = clean_answer_markdown(
        sum_res.get("overall_summary", ""),
        preserve_missing_notice=not sum_res.get("has_context", True),
        strip_inline_file_citations=True,
    )
    parts: List[str] = [f"### {title}\n"]
    if overall:
        parts.append(f"#### Executive Summary\n{overall}\n")

    dims = sum_res.get("dimensions", {}) or {}
    if dims:
        for dim_title, dim_info in dims.items():
            raw_content = (
                dim_info.get("content") or dim_info.get("summary") or ""
                if isinstance(dim_info, dict)
                else str(dim_info or "")
            )
            if is_redundant_missing_statement(raw_content):
                continue
            clean_dim = clean_answer_markdown(
                raw_content,
                preserve_missing_notice=False,
                strip_inline_file_citations=True,
            )
            if clean_dim and not is_redundant_missing_statement(clean_dim):
                parts.append(f"#### {dim_title}\n{clean_dim}\n")

    if len(parts) == 1:
        parts.append("No relevant details were retrieved for this paper.")

    return "\n".join(parts).strip()


def format_comparison_for_display(comp_res: Dict[str, Any]) -> str:
    """
    Format PaperComparator output cleanly from structured data:
    - Excludes embedded citation appendices and engine banners.
    - Replaces redundant missing-info matrix cells with '—'.
    - Cleans inline bracket clutter while preserving the Markdown comparison table and prose.
    """
    resolved_titles = comp_res.get("paper_titles") or {}
    matrix = comp_res.get("matrix") or {}
    dimensions = comp_res.get("dimensions") or list(matrix.keys())

    lines: List[str] = []
    if resolved_titles:
        titles = list(resolved_titles.values())
        lines.append(f"**Compared Papers:** {', '.join(titles)}\n")

    if dimensions and resolved_titles:
        titles = list(resolved_titles.values())
        lines.append("### Comparison Matrix\n")
        header = "| Dimension | " + " | ".join(titles) + " |"
        sep = "| --- | " + " | ".join("---" for _ in titles) + " |"
        lines.extend([header, sep])

        for dim in dimensions:
            row_map = matrix.get(dim, {})
            cells: List[str] = []
            for t in titles:
                raw_cell = str(row_map.get(t, "")).strip()
                if is_redundant_missing_statement(raw_cell):
                    cells.append("—")
                else:
                    clean_cell = clean_answer_markdown(
                        raw_cell,
                        preserve_missing_notice=False,
                        strip_inline_file_citations=True,
                    ).replace("\n", " ")
                    cells.append(clean_cell if clean_cell else "—")
            lines.append(f"| **{dim}** | " + " | ".join(cells) + " |")
        lines.append("")

    for heading, key in (
        ("Common Approaches", "common_approaches"),
        ("Methodological Differences", "methodological_differences"),
        ("Research Gaps", "research_gaps"),
    ):
        val = str(comp_res.get(key) or "").strip()
        if val and not is_redundant_missing_statement(val):
            clean_val = clean_answer_markdown(
                val,
                preserve_missing_notice=False,
                strip_inline_file_citations=True,
            )
            if clean_val:
                lines.append(f"### {heading}\n{clean_val}\n")

    if not lines:
        fallback = comp_res.get("markdown_report") or comp_res.get("raw_response") or ""
        return clean_answer_markdown(fallback, preserve_missing_notice=False, strip_inline_file_citations=True)

    return "\n".join(lines).strip()


def format_insights_for_display(insights_res: Dict[str, Any]) -> str:
    """
    Format ResearchInsightsEngine output cleanly without embedded citation blocks
    or redundant boilerplate while keeping Author-Stated vs AI-Inferred separation.
    """
    lines: List[str] = []
    trends = insights_res.get("trends") or {}
    trend_labels = [
        ("algorithms_and_models", "Frequently Used Algorithms and Models"),
        ("methodologies", "Common Methodologies and Frameworks"),
        ("datasets", "Frequently Used Datasets and Corpora"),
        ("evaluation_metrics", "Common Evaluation Metrics"),
        ("emerging_approaches", "Emerging Approaches"),
    ]
    trend_blocks: List[str] = []
    for key, label in trend_labels:
        val = str(trends.get(key) or "").strip()
        if val and not is_redundant_missing_statement(val):
            cval = clean_answer_markdown(val, preserve_missing_notice=False, strip_inline_file_citations=True)
            if cval:
                trend_blocks.append(f"#### {label}\n{cval}")
    if trend_blocks:
        lines.append("### Cross-Paper Research Trends\n" + "\n\n".join(trend_blocks) + "\n")

    for heading, key in (
        ("Recurring Research Problems", "recurring_problems"),
        ("Common Limitations", "common_limitations"),
    ):
        val = str(insights_res.get(key) or "").strip()
        if val and not is_redundant_missing_statement(val):
            cval = clean_answer_markdown(val, preserve_missing_notice=False, strip_inline_file_citations=True)
            if cval:
                lines.append(f"### {heading}\n{cval}\n")

    evo = insights_res.get("research_evolution") or {}
    evo_content = str(evo.get("content") or "").strip()
    if evo_content:
        clean_evo = clean_answer_markdown(
            evo_content,
            preserve_missing_notice=not evo.get("available", False),
            strip_inline_file_citations=True,
        )
        if clean_evo:
            lines.append(f"### Research Evolution\n{clean_evo}\n")

    future = insights_res.get("future_opportunities") or {}
    future_blocks: List[str] = []
    for label, key in (
        ("Author-Stated Future Directions", "author_stated_directions"),
        ("AI-Inferred Research Opportunities", "ai_inferred_opportunities"),
    ):
        val = str(future.get(key) or "").strip()
        if val and not is_redundant_missing_statement(val):
            cval = clean_answer_markdown(val, preserve_missing_notice=False, strip_inline_file_citations=True)
            if cval:
                future_blocks.append(f"#### {label}\n{cval}")
    if future_blocks:
        lines.append("### Future Research Opportunities\n" + "\n\n".join(future_blocks) + "\n")

    if not lines:
        return clean_answer_markdown(
            insights_res.get("markdown_report", ""),
            preserve_missing_notice=True,
            strip_inline_file_citations=True,
        )
    return "\n".join(lines).strip()


def build_clean_copy_text(
    raw_answer_markdown: str,
    *,
    query: str = "",
    has_context: bool = True,
) -> str:
    """
    Produce copy-ready answer Markdown excluding Sources & References, filenames,
    page numbers, internal document IDs, and UI chrome.
    """
    preserve = should_preserve_missing_notice(query=query, has_context=has_context)
    return clean_answer_markdown(
        raw_answer_markdown,
        preserve_missing_notice=preserve,
        strip_inline_file_citations=True,
    )


def _inline_md_to_html(text: str) -> str:
    """Convert inline Markdown emphasis/code/links into escaped HTML."""
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r'<a href="\2" target="_blank" rel="noopener">\1</a>',
        escaped,
    )
    return escaped


def _inline_md_to_plain(text: str) -> str:
    """Convert inline Markdown syntax into clean readable plain text."""
    out = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"\1", out)
    out = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", out)
    return out


def markdown_to_rich_html(clean_markdown: str) -> str:
    """Convert clean Markdown answer into clean HTML suitable for Word/Google Docs paste."""
    if not clean_markdown:
        return ""

    lines = clean_markdown.splitlines()
    html_parts: List[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped in ("---", "***", "___"):
            html_parts.append("<hr/>")
            i += 1
            continue

        hdr = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if hdr:
            lvl = min(len(hdr.group(1)), 6)
            html_parts.append(f"<h{lvl}>{_inline_md_to_html(hdr.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        # Markdown Table block
        if "|" in stripped and i + 1 < n and re.match(r"^\|?\s*[-:| ]+\|[-:| ]*$", lines[i + 1].strip()):
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows: List[List[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                row_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(row_cells)
                i += 1
            table_html = [
                '<table border="1" cellspacing="0" cellpadding="6" style="border-collapse:collapse;">',
                "<thead><tr>" + "".join(f"<th>{_inline_md_to_html(c)}</th>" for c in header_cells) + "</tr></thead>",
                "<tbody>",
            ]
            for r in rows:
                table_html.append("<tr>" + "".join(f"<td>{_inline_md_to_html(c)}</td>" for c in r) + "</tr>")
            table_html.append("</tbody></table>")
            html_parts.append("".join(table_html))
            continue

        # Unordered list
        if re.match(r"^[-*•]\s+", stripped):
            items: List[str] = []
            while i < n and re.match(r"^\s*[-*•]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*•]\s+", "", lines[i]).strip()
                items.append(f"<li>{_inline_md_to_html(item_txt)}</li>")
                i += 1
            html_parts.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_txt = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                items.append(f"<li>{_inline_md_to_html(item_txt)}</li>")
                i += 1
            html_parts.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Blockquote
        if stripped.startswith(">"):
            quote_lines = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(_inline_md_to_html(lines[i].strip().lstrip(">").strip()))
                i += 1
            html_parts.append("<blockquote>" + "<br/>".join(quote_lines) + "</blockquote>")
            continue

        # Paragraph
        para_lines: List[str] = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur in ("---", "***", "___")
                or re.match(r"^(#{1,6})\s+", cur)
                or re.match(r"^[-*•]\s+", cur)
                or re.match(r"^\d+\.\s+", cur)
                or cur.startswith(">")
                or ("|" in cur and i + 1 < n and re.match(r"^\|?\s*[-:| ]+\|[-:| ]*$", lines[i + 1].strip()))
            ):
                break
            para_lines.append(_inline_md_to_html(cur))
            i += 1
        if para_lines:
            html_parts.append("<p>" + " ".join(para_lines) + "</p>")

    return "\n".join(html_parts)


def markdown_to_clean_plain_text(clean_markdown: str) -> str:
    """Convert clean Markdown into cleanly formatted plain text for clipboard paste."""
    if not clean_markdown:
        return ""

    out_lines: List[str] = []
    lines = clean_markdown.splitlines()
    i = 0
    n = len(lines)

    while i < n:
        stripped = lines[i].strip()
        if not stripped:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            i += 1
            continue

        if stripped in ("---", "***", "___"):
            i += 1
            continue

        hdr = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if hdr:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            out_lines.append(_inline_md_to_plain(hdr.group(2).strip()))
            i += 1
            continue

        # Table separator line -> skip
        if re.match(r"^\|?\s*[-:| ]+\|[-:| ]*$", stripped):
            i += 1
            continue

        # Table data/header row -> tab-separated clean row for Word/Docs/Excel
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [_inline_md_to_plain(c.strip()) for c in stripped.strip("|").split("|")]
            out_lines.append(" | ".join(cells))
            i += 1
            continue

        # Bullet list
        bullet_m = re.match(r"^(\s*)[-*•]\s+(.+)$", lines[i])
        if bullet_m:
            indent = "  " * (len(bullet_m.group(1)) // 2)
            out_lines.append(f"{indent}• {_inline_md_to_plain(bullet_m.group(2).strip())}")
            i += 1
            continue

        # Numbered list
        num_m = re.match(r"^(\s*)(\d+\.)\s+(.+)$", lines[i])
        if num_m:
            indent = "  " * (len(num_m.group(1)) // 2)
            out_lines.append(f"{indent}{num_m.group(2)} {_inline_md_to_plain(num_m.group(3).strip())}")
            i += 1
            continue

        out_lines.append(_inline_md_to_plain(stripped))
        i += 1

    return "\n".join(out_lines).strip()
