# System Architecture

## Purpose

This document describes the modular architecture of the AI Research Paper Intelligence Platform, explaining the responsibility of each module, how data flows through the system, and the design decisions behind the layer separation.

---

## Architectural Layers

The system is organized into six distinct logical layers, each with a single, well-defined responsibility:

```
┌────────────────────────────────────────────────────────────────┐
│  LAYER 6: Evaluation & Benchmarking                            │
│  src/benchmark.py                                              │
├────────────────────────────────────────────────────────────────┤
│  LAYER 5: Higher-Order Analysis                                │
│  src/summarizer.py  src/comparator.py  src/insights.py         │
├────────────────────────────────────────────────────────────────┤
│  LAYER 4: Generation (LLM)                                     │
│  src/llm_service.py  src/rag_pipeline.py  utils/citations.py   │
├────────────────────────────────────────────────────────────────┤
│  LAYER 3: Retrieval                                            │
│  src/retriever.py                                              │
├────────────────────────────────────────────────────────────────┤
│  LAYER 2: Vectorization & Storage                              │
│  src/embeddings.py  src/vector_store.py                        │
├────────────────────────────────────────────────────────────────┤
│  LAYER 1: Ingestion                                            │
│  src/pdf_processor.py  src/text_cleaner.py  src/text_chunker.py│
├────────────────────────────────────────────────────────────────┤
│  FOUNDATION: Config & Utilities                                │
│  config/settings.py  utils/helpers.py                          │
└────────────────────────────────────────────────────────────────┘
```

---

## Module Responsibilities

### Foundation Layer

#### `config/settings.py`
- **Role:** Centralized configuration hub
- **What it does:** Loads `.env` variables at startup via `python-dotenv`. Exposes typed constants (`CHUNK_SIZE`, `EMBEDDING_MODEL_NAME`, `GROQ_API_KEY`, etc.) to all other modules.
- **Key design decision:** A single import point for configuration prevents scattered `os.getenv()` calls throughout the codebase and makes configuration auditing trivial.

#### `utils/helpers.py`
- **Role:** General-purpose I/O utilities
- **What it does:** `generate_doc_id()` creates SHA-256 based deterministic document identifiers. `get_unique_filepath()` prevents filename collisions when saving PDFs. `format_file_size()` formats byte counts for display.

#### `utils/citations.py`
- **Role:** Citation formatting and context assembly
- **What it does:** `build_rag_context()` formats retrieved chunks into numbered context blocks for LLM prompts. `extract_citations()` deduplicates by `(paper_title, page_number)` pairs. `format_citations_markdown()` renders citations for display.

---

### Layer 1: Ingestion

#### `src/pdf_processor.py` — `PDFProcessor`
- **Role:** PDF validation and page-wise text extraction
- **Input:** Raw PDF bytes (from Streamlit file uploader)
- **Output:** `{"doc_id": str, "filename": str, "total_pages": int, "pages": [{"page_number": int, "text": str, "character_count": int}], "warnings": [str]}`
- **Validation chain:**
  1. File extension check (`.pdf` only)
  2. Non-empty bytes check
  3. PDF magic header check (`%PDF-` in first 1024 bytes)
  4. PyMuPDF parse attempt (catches corruption)
  5. Encryption/password check
  6. Zero-page check
- **Key design decision:** Page-level isolation is enforced at this stage. Each page is extracted independently and tagged with its 1-based page number. This is what enables the platform's verifiable `[Paper Title, Page N]` citations.

#### `src/text_cleaner.py` — `TextCleaner`
- **Role:** Text normalization without semantic loss
- **Input:** Raw extracted page text
- **Output:** Clean, normalized text
- **Operations:** Hyphenated line-break repair (`sci-\nentific` → `scientific`), excessive whitespace collapse, control character removal, consecutive blank line reduction.
- **Key design decision:** Mathematical notation (`α`, `∑`, `≤`) and programming syntax are explicitly preserved. Only structural noise is removed.

#### `src/text_chunker.py` — `TextChunker`
- **Role:** Sliding-window text segmentation
- **Input:** Cleaned page text + page metadata
- **Output:** List of chunk dictionaries with `chunk_id`, `text`, `page_number`, `chunk_index`, `document_id`, `paper_title`
- **Algorithm:** Word-boundary sliding window. Each chunk contains `CHUNK_SIZE` words with `CHUNK_OVERLAP` words shared with the next chunk.
- **Key design decision:** Chunks are **strictly page-isolated**. The chunker processes one page at a time and never creates a chunk that spans two pages. This guarantees that every chunk has an accurate single page number for citation.

---

### Layer 2: Vectorization & Storage

#### `src/embeddings.py` — `EmbeddingService`
- **Role:** Semantic vector generation
- **Input:** Text strings (single or batch)
- **Output:** 384-dimensional numpy arrays, L₂-normalized
- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Key design decision:** Singleton pattern — the model is loaded once and cached as a class-level instance. Loading the transformer model takes ~1 second; reloading it for every embedding request would be prohibitively slow.

#### `src/vector_store.py` — `VectorStore`
- **Role:** ChromaDB collection management
- **Input:** Embedded chunks with metadata
- **Output:** Persistent ChromaDB collection
- **Index type:** HNSW (Hierarchical Navigable Small World graph) with cosine distance metric
- **Key design decision:** Embeddings are L₂-normalized before storage. With unit-length vectors, cosine distance is mathematically equivalent to Euclidean (L₂) distance. ChromaDB's HNSW implementation is configured with `hnsw:space: cosine`.

---

### Layer 3: Retrieval

#### `src/retriever.py` — `Retriever`
- **Role:** Semantic similarity search
- **Input:** Natural language query string
- **Output:** Ranked list of relevant chunks with metadata and similarity scores
- **Algorithm:**
  1. Embed the query using `EmbeddingService`
  2. Query ChromaDB for top-K results by cosine similarity
  3. Apply similarity score threshold filter (removes low-quality matches)
  4. Return ranked chunks with full metadata
- **Key design decision:** Top-K is clamped to the actual number of stored chunks to prevent ChromaDB errors on small collections.

---

### Layer 4: Generation

#### `src/llm_service.py` — `LLMService`
- **Role:** Provider-agnostic LLM client
- **Supported providers:** Groq (`groq` SDK), Gemini (`google.genai` SDK), OpenAI (REST via `requests`)
- **Key design decision:** Temperature is fixed at `0.0` for all providers. This maximizes output reproducibility and academic fidelity — the LLM should not creatively extrapolate from retrieved context.
- **Error handling:** Distinct exception types (`APIKeyMissingError`, `ProviderNotSupportedError`, `LLMError`) enable specific UI error messages without exposing raw API error details to users.

#### `src/rag_pipeline.py` — `RAGPipeline`
- **Role:** Full RAG orchestration
- **Input:** User question
- **Output:** `{"answer": str, "citations": [...], "context_chunks": [...], "query": str}`
- **Pipeline steps:** embed query → retrieve chunks → build context → construct prompt → generate answer → extract citations
- **Key design decision:** System prompt explicitly instructs the LLM: "If the answer cannot be found in the provided context passages, clearly state that the information is not available in the uploaded documents." This is the primary hallucination guard.

#### `utils/citations.py`
- **Role:** Citation assembly and formatting (described above in Foundation)

---

### Layer 5: Higher-Order Analysis

#### `src/summarizer.py` — `PaperSummarizer`
- **Role:** Structured 8-dimension paper summarization
- **8 dimensions:** Problem Statement, Methodology, Dataset & Experiments, Results & Performance, Limitations & Weaknesses, Contributions, Future Work, Key Terminology
- **Key design decision:** Each dimension is retrieved and summarized independently. This prevents one dimension from "bleeding" context into another and allows partial summarization (users can select specific dimensions).

#### `src/comparator.py` — `PaperComparator`
- **Role:** Multi-paper side-by-side comparison matrix
- **9 comparison dimensions:** Research Problem, Proposed Approach, Architecture, Dataset, Evaluation Metrics, Key Results, Limitations, Novel Contributions, Future Work
- **Key design decision:** Requires minimum 2 distinct papers (enforced by `doc_id` deduplication check). Common approaches, key differences, and research gaps are identified as separate analysis sections beyond the matrix.

#### `src/insights.py` — `InsightEngine`
- **Role:** Cross-paper trend and opportunity analysis
- **5 analysis dimensions:** Recurring problems, common limitations, chronological evolution, author-stated opportunities, AI-inferred opportunities
- **Key design decision:** Author-stated vs AI-inferred future directions are explicitly and permanently separated. What the papers' authors write as future work is treated as factual attribution; what the LLM reasons beyond the text is flagged as AI inference.

---

### Layer 6: Evaluation

#### `src/benchmark.py` — `PerformanceProfiler`, `RetrievalEvaluator`, `CitationEvaluator`
- **Role:** Quantitative performance measurement
- **PerformanceProfiler:** Wall-clock timing using `time.perf_counter()` for 9 pipeline stages
- **RetrievalEvaluator:** Precision@K, Recall@K, MRR against explicit ground truth query sets
- **CitationEvaluator:** Structural citation validation (title existence, page bounds, lexical overlap)
- **Key design decision:** Citation structural validity is explicitly separated from semantic factual fidelity. Automated checks can verify that a citation points to a real page of a real document; they cannot verify that the LLM faithfully represents what that page says.

---

## Application Entry Point

#### `app.py`
- **Role:** Streamlit application shell and navigation router
- **Structure:** Sidebar navigation with 7 sections, session state management for uploaded documents, benchmark results, and LLM configuration
- **State management:** Streamlit's `st.session_state` stores the list of indexed papers, pipeline objects, and cached results between user interactions

---

## Data Flow Summary

```
PDF bytes
   ↓ PDFProcessor.extract_pages_from_bytes()
Page-wise text dict (page_number, text, char_count)
   ↓ TextCleaner.clean_page()
Cleaned page text
   ↓ TextChunker.chunk_page()
Chunk list (text, page_number, chunk_id, document_id, paper_title)
   ↓ EmbeddingService.embed_chunks()
Chunk list + embedding vectors (384-dim, L₂-normalized)
   ↓ VectorStore.add_chunks()
Stored in ChromaDB (persists to disk)

   [Later, on user query:]

User query string
   ↓ EmbeddingService.embed_query()
Query vector (384-dim)
   ↓ Retriever.retrieve()
Ranked chunks (text + metadata + similarity score)
   ↓ build_rag_context()
Formatted context string with passage numbers and source attribution
   ↓ LLMService.generate(prompt, system_prompt)
Raw LLM response text
   ↓ extract_citations()
Deduplicated citations [(paper_title, page_number, similarity_score)]
   ↓ format_citations_markdown()
Final answer + rendered citation list
```
