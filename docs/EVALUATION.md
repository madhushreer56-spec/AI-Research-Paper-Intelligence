# Evaluation Methodology

## Overview

The platform's evaluation framework (`src/benchmark.py`) provides three distinct measurement categories:

1. **Component Latency Profiling** — How fast is each stage of the pipeline?
2. **Information Retrieval (IR) Quality Evaluation** — How accurately does the retriever surface relevant content?
3. **Citation Validity Audit** — Are the generated citations structurally valid?

Each category is designed to be honest about what it measures and what it cannot measure.

---

## 1. Component Latency Profiling

### Implementation

```python
# src/benchmark.py — PerformanceProfiler
import time

start = time.perf_counter()
result = component.execute(input_data)
elapsed_ms = (time.perf_counter() - start) * 1000
```

**Why `time.perf_counter()`?**
- Returns wall-clock time with sub-microsecond resolution on modern hardware
- Immune to system clock adjustments (NTP sync, daylight saving changes)
- Always monotonically increasing — cannot go backward
- More precise than `time.time()` or `datetime.now()`

### Profiled Components

| Stage | What is Measured | Typical Latency |
|---|---|---|
| PDF Extraction | `PDFProcessor.extract_pages_from_bytes()` | 100–500ms per paper |
| Text Chunking | `TextChunker.chunk_page()` × all pages | 10–50ms per paper |
| Embedding Generation | `EmbeddingService.embed_chunks()` | 50–200ms per paper |
| ChromaDB Insertion | `VectorStore.add_chunks()` | 20–100ms per batch |
| Vector Retrieval | `Retriever.retrieve()` | 5–30ms per query |
| RAG Query (total) | Retrieval + prompt build + LLM call | 500ms–5s (LLM dominates) |
| Summarization | Per-dimension retrieval + LLM call | 1–3s per dimension |
| Comparison | Multi-paper retrieval + LLM call | 2–10s per comparison |
| Insights | Multi-paper retrieval + LLM call | 2–8s per analysis |

> **Note:** LLM API latency is dominated by network round-trip time and provider server load. It is measured but should not be used to benchmark the local components.

### Result Format

```python
{
    "stage":          "Embedding Generation",
    "status":         "SUCCESS",
    "latency_ms":     87.3,
    "chunks_created": 42,
    "error":          None
}
```

---

## 2. Information Retrieval Quality Evaluation

### Ground Truth Methodology

The IR evaluation requires a **test dataset**: a list of queries paired with the document ID(s) that contain the correct answer.

```python
test_dataset = [
    {
        "query":       "What is the attention mechanism?",
        "relevant_doc_ids": ["doc_attention_paper_a1b2c3"],
        "top_k":       5
    },
    ...
]
```

**Important:** Relevance labels must be created by a human expert who has read the papers. The system does not auto-generate ground truth — that would create circular evaluation.

### Precision@K

**Definition:** Of the top-K retrieved chunks, what fraction come from a relevant document?

```
Precision@K = |Retrieved_K ∩ Relevant| / K
```

**Example:** If K=5 and 3 of the top-5 chunks come from the target paper:
```
Precision@5 = 3/5 = 0.60 = 60%
```

**Interpretation:**
- High Precision@K → System rarely wastes context slots on irrelevant content
- Low Precision@K → Top results include many irrelevant passages

### Recall@K

**Definition:** Of all relevant chunks in the database, what fraction appear in the top-K results?

```
Recall@K = |Retrieved_K ∩ Relevant| / |Total_Relevant|
```

**Example:** If the target paper has 20 chunks in the database and 4 appear in top-5:
```
Recall@5 = 4/20 = 0.20 = 20%
```

**Interpretation:**
- Recall@K increases with K (retrieving more chunks covers more relevant content)
- Low Recall@K means the system misses many relevant passages

### Mean Reciprocal Rank (MRR)

**Definition:** How quickly does the system surface the first correct result?

```
RR(query) = 1 / rank_of_first_relevant_result

MRR = (1/|Q|) × Σ RR(query_i)
```

**Example:** Across 3 queries:
- Query 1: First relevant result at rank 1 → RR = 1/1 = 1.000
- Query 2: First relevant result at rank 3 → RR = 1/3 = 0.333
- Query 3: First relevant result at rank 2 → RR = 1/2 = 0.500
```
MRR = (1.000 + 0.333 + 0.500) / 3 = 0.611
```

**Interpretation:**
- MRR = 1.0 → Perfect: first result is always correct
- MRR = 0.5 → First correct result is on average at rank 2
- MRR < 0.3 → System struggles to rank relevant content first

### Limitations of Automated IR Evaluation

1. **Ground truth is expensive:** Requires human annotation of relevant documents per query.
2. **Chunk-level vs document-level relevance:** A chunk from a relevant paper might be irrelevant to the specific question (the paper is relevant, but this particular chunk discusses something unrelated).
3. **Coverage bias:** Test queries are typically drawn from papers already in the database — real user queries may be more diverse.

---

## 3. Citation Validity Audit

### Critical Distinction: Structural vs Semantic Validity

This is the most important distinction in the evaluation framework.

| Validation Type | What We Check | Automated? |
|---|---|---|
| **Structural validity** | Does the cited paper exist in the database? | ✅ Yes |
| **Structural validity** | Is the page number within `[1, total_pages]`? | ✅ Yes |
| **Lexical grounding** | Is there token overlap between claim and chunk text? | ✅ Yes (approximate) |
| **Semantic accuracy** | Does the LLM faithfully represent what that page says? | ❌ No — human review required |
| **Factual correctness** | Is the underlying claim scientifically accurate? | ❌ No — domain expert required |

### Automated Checks (src/benchmark.py — CitationEvaluator)

#### Check 1: Title Existence Rate
```python
valid_title = paper_title in known_document_titles
```
Verifies that the cited paper title matches a document that was actually uploaded and indexed. Invalid if the LLM hallucinated a paper name that doesn't exist in the database.

#### Check 2: Page Bounds Check
```python
valid_page = 1 <= page_number <= total_pages_for_this_document
```
Verifies that the cited page number is physically possible. Invalid if the LLM cites "Page 47" of a 15-page paper.

#### Check 3: Lexical Support Score
```python
claim_tokens = set(claim_text.lower().split())
chunk_tokens = set(chunk_text.lower().split())
overlap = len(claim_tokens ∩ chunk_tokens)
support_score = overlap / len(claim_tokens)
```
Measures whether key vocabulary from the cited claim actually appears in the retrieved chunk. A score of 0.0 suggests the LLM may have cited the wrong passage; a score of 0.6+ suggests reasonable grounding.

**Limitation:** Lexical overlap is a proxy for semantic support, not a guarantee. The LLM may accurately paraphrase a passage using different vocabulary (low overlap score despite correct citation), or may cite a passage that shares vocabulary with the wrong claim (high overlap score despite incorrect citation).

### Audit Result Structure

```python
{
    "total_citations":        12,
    "valid_title_rate":       1.0,     # 100% of titles exist in DB
    "valid_page_rate":        0.917,   # 11/12 page numbers are in bounds
    "out_of_bounds_count":    1,
    "lexical_support_score":  0.73,    # Average token overlap
    "audit_verdict":          "AUTOMATICALLY_VALID",
    "evaluation_notice":      "Automated checks verify structural validity only.
                               Semantic accuracy requires human expert review."
}
```

### Verdict Categories

| Verdict | Meaning |
|---|---|
| `AUTOMATICALLY_VALID` | All structural checks passed |
| `AUTOMATICALLY_INVALID` | One or more structural checks failed |
| `REQUIRES_MANUAL_REVIEW` | Structural checks passed but lexical support is below threshold |

---

## 4. End-to-End Evaluation Limitations

The following tests **cannot be performed automatically** and require manual verification:

| Test | Why Manual? | How to Verify |
|---|---|---|
| LLM answer correctness | No ground truth answers in automated suite | Have domain expert read answer + source page |
| Semantic citation accuracy | Requires reading comprehension | Compare cited page to claim manually |
| Cross-paper insight validity | No objective truth for "trends" | Have researcher validate with domain knowledge |
| Scanned PDF behavior | No scanned PDFs in test suite | Test manually with a known scanned PDF |
| API rate limit handling | Cannot trigger rate limits safely | Monitor API console during heavy use |
| Database persistence | Requires real app restart | Restart Streamlit server and verify papers persist |

---

## 5. Benchmarking Outputs

### CSV Export Format

```csv
Stage,Status,Latency_ms,Error
PDF Extraction,SUCCESS,234.5,
Text Chunking,SUCCESS,12.3,
Embedding Generation,SUCCESS,87.4,
ChromaDB Insertion,SUCCESS,45.1,
Vector Retrieval,SUCCESS,8.2,
RAG Query,SUCCESS,1823.4,
```

### Markdown Report

The Markdown benchmark report includes:
1. Component execution latency table (Markdown table)
2. IR quality evaluation section (Precision@K, Recall@K, MRR)
3. Citation validity audit section (all metrics + evaluation notice)
4. Ground truth methodology statement
5. Human review requirement notice

The evaluation notice is non-removable and reads:
> "Automated checks verify structural validity only. Semantic accuracy — whether the LLM faithfully and correctly represents the content of the cited passage — requires human expert review and cannot be determined by automated tooling."
