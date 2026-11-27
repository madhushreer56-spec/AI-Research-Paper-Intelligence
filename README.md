# ResearchMate AI
### Your Personal AI-Powered Research Assistant

> An end-to-end, production-grade conversational AI platform for interacting with academic literature through natural language, automatic PDF ingestion, verifiable in-text page citations, structured 8-dimension summarization, multi-paper comparative analysis, research gap discovery, formal literature review generation, and interactive comprehension quizzes. Built from first principles with zero black-box orchestration frameworks.

---

## Table of Contents

1. [Overview](#overview)
2. [Problem Statement](#problem-statement)
3. [Objectives](#objectives)
4. [Key Features](#key-features)
5. [Technology Stack](#technology-stack)
6. [System Architecture](#system-architecture)
7. [RAG Workflow](#rag-workflow)
8. [Project Folder Structure](#project-folder-structure)
9. [Installation from Scratch](#installation-from-scratch)
10. [Environment Variable Configuration](#environment-variable-configuration)
11. [How to Run the Application](#how-to-run-the-application)
12. [How to Use Each Feature](#how-to-use-each-feature)
13. [Database and Embedding Explanation](#database-and-embedding-explanation)
14. [Benchmarking Methodology](#benchmarking-methodology)
15. [Testing Information](#testing-information)
16. [Known Limitations](#known-limitations)
17. [Future Enhancements](#future-enhancements)

---

## Overview

The **AI Research Paper Intelligence Platform** is a fully modular, interview-ready application that enables researchers, students, and academics to interact with scientific literature through natural language. It transforms static PDF research papers into a searchable, queryable, and comparable knowledge base powered by vector embeddings and large language models.

The entire RAG pipeline — from PDF parsing to grounded, citation-backed LLM responses — is implemented without opaque orchestration frameworks (no LangChain, no LlamaIndex), making every architectural decision transparent and explainable in technical interviews.

---

## Problem Statement

Academic research produces thousands of papers across multiple domains. Researchers struggle to:
- Quickly extract key ideas from dense multi-page papers
- Find relevant passages across a large collection of documents
- Ask natural-language questions grounded in specific papers
- Compare methodologies and findings across multiple papers
- Identify research trends, gaps, and future directions

Traditional keyword search is inadequate. This platform uses **semantic search** and **LLM-powered synthesis** to solve these problems.

---

## Objectives

1. Build a transparent, production-quality RAG pipeline from first principles
2. Enable page-level citation tracking so every answer can be traced to its source
3. Support structured 8-dimension paper summarization for academic analysis
4. Enable multi-paper side-by-side comparative analysis
5. Generate cross-paper research insights, trends, and future opportunities
6. Provide quantitative performance benchmarking (latency, Precision@K, Recall@K, MRR)
7. Maintain zero fabrication: if information is not in the text, state it explicitly

---

## Key Features

| Feature | Description |
|---|---|
| **📄 PDF Upload & Processing** | Validates and extracts page-wise text from research PDFs using PyMuPDF. Detects corrupted, encrypted, and scanned-only files. |
| **🧹 Text Cleaning** | Normalizes whitespace, repairs hyphenated line breaks, removes control characters while preserving mathematical notation. |
| **✂️ Semantic Chunking** | Sliding-window chunking with configurable overlap. Chunks are strictly page-isolated — they never cross page boundaries, ensuring verifiable citations. |
| **🔢 Vector Embeddings** | Generates 384-dimensional L₂-normalized embeddings using `all-MiniLM-L6-v2`. Singleton model caching prevents redundant loads. |
| **🗄️ ChromaDB Storage** | Persistent local vector database with HNSW cosine similarity indexing. Survives application restarts. |
| **🔍 Semantic Search** | Retrieves top-K most semantically relevant passages using cosine similarity. Configurable similarity threshold filtering. |
| **🤖 RAG Q&A** | Full Retrieval-Augmented Generation pipeline. Answers are grounded in retrieved passages with explicit page-level citations `[Paper Title, Page N]`. |
| **📋 Paper Summarization** | Structured 8-dimension summarization: Problem Statement, Methodology, Dataset, Results, Limitations, Contributions, Future Work, Terminology. |
| **⚖️ Multi-Paper Comparison** | Side-by-side 9-dimension comparison matrix across 2–5 papers. Identifies common approaches, key differences, and research gaps. |
| **💡 Research Insights** | Cross-paper trend analysis, recurring problems, chronological evolution (when years available), author-stated vs AI-inferred opportunities. |
| **📊 Performance Benchmarking** | Component latency profiling, IR quality evaluation (Precision@K, Recall@K, MRR), citation structural validity audit. CSV and Markdown export. |

---

## Technology Stack

| Component | Technology | Version |
|---|---|---|
| **Frontend** | Streamlit | ≥ 1.35.0 |
| **PDF Extraction** | PyMuPDF (`fitz`) | ≥ 1.24.0 |
| **Embedding Model** | Sentence Transformers — `all-MiniLM-L6-v2` | ≥ 3.0.0 |
| **Vector Database** | ChromaDB (local persistent) | ≥ 0.5.0 |
| **LLM: Groq** | `llama-3.3-70b-versatile` | via `groq` ≥ 0.9.0 |
| **LLM: Gemini** | `gemini-2.0-flash` | via `google-genai` ≥ 3.0.0 |
| **LLM: OpenAI** | `gpt-4o-mini` | via `requests` REST |
| **Data Handling** | Pandas | ≥ 2.2.0 |
| **Config** | python-dotenv | ≥ 1.0.1 |
| **Testing** | Pytest | ≥ 8.2.0 |
| **Language** | Python | 3.11+ |

> **No LangChain. No LlamaIndex.** Every component is implemented directly so the mechanics are transparent and interview-ready.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Document Ingestion"]
        PDF[Research Paper PDFs] --> PyMuPDF[PyMuPDF Extractor\nPage-wise text + page numbers]
        PyMuPDF --> Cleaner[Text Cleaner\nNormalize whitespace, repair hyphens]
        Cleaner --> Chunker[Sliding Window Chunker\nPage-isolated chunks with overlap]
    end

    subgraph Vectorization["2. Embedding & Storage"]
        Chunker --> SBERT[Sentence Transformers\nall-MiniLM-L6-v2 → 384-dim vectors]
        SBERT --> ChromaDB[(ChromaDB\nPersistent HNSW cosine index)]
    end

    subgraph Retrieval["3. Semantic Retrieval"]
        UserQuery[User Research Query] --> QueryEmbed[Embed Query\n384-dim vector]
        QueryEmbed --> SimilaritySearch[Cosine Similarity Search\nTop-K ranked results]
        ChromaDB -.-> SimilaritySearch
        SimilaritySearch --> RankedChunks[Context Chunks\nWith paper title + page number]
    end

    subgraph Generation["4. LLM Synthesis"]
        RankedChunks --> PromptTemplate[Grounded Prompt\nContext + query assembled]
        UserQuery --> PromptTemplate
        PromptTemplate --> LLM[Configured LLM\nGroq / Gemini / OpenAI]
        LLM --> CitedResponse[Answer with Citations\n[Paper Title, Page N]]
    end

    subgraph Analysis["5. Higher-Level Analysis"]
        ChromaDB -.-> Summarizer[8-Dimension Summarizer]
        ChromaDB -.-> Comparator[Multi-Paper Comparison Matrix]
        ChromaDB -.-> Insights[Cross-Paper Research Insights]
    end

    subgraph Evaluation["6. Benchmarking"]
        ChromaDB -.-> Benchmark[Performance Profiler\nLatency · Precision@K · MRR · Citation Audit]
    end
```

---

## RAG Workflow

**Step-by-step: from user query to grounded answer**

```
1. USER QUERY:  "What attention mechanism does the paper use?"

2. EMBED QUERY:
   query_vector = SentenceTransformer.encode(query)
   # → 384-dimensional float32 vector, L₂ normalized

3. VECTOR SEARCH:
   results = ChromaDB.query(query_embeddings=[query_vector], n_results=5)
   # Returns top-5 chunks by cosine similarity

4. CONTEXT ASSEMBLY:
   context = ""
   For each chunk:
       context += f"[Passage {i}] Source: {paper_title}, Page {page_number}\n{text}"

5. PROMPT CONSTRUCTION:
   system_prompt = "You are a research assistant. Answer ONLY using the provided context.
                   Include [Paper Title, Page N] citations for every claim."
   user_prompt   = f"Context:\n{context}\n\nQuestion: {query}"

6. LLM CALL (temperature=0.0 for determinism):
   answer = LLMService.generate(user_prompt, system_prompt)

7. CITATION EXTRACTION:
   citations = extract_citations(retrieved_chunks)
   # Deduplicates by (paper_title, page_number)

8. RESPONSE:
   Answer text + verified source citations
```

**Key design decision:** Temperature is set to `0.0` to maximize output reproducibility. This is critical for academic grounding — the LLM must not creatively extrapolate from retrieved context.

---

## Project Folder Structure

```text
AI-Research-Paper-Intelligence/
│
├── app.py                          # Streamlit application — navigation & all UI sections
│
├── config/
│   └── settings.py                 # Centralized config: paths, hyperparameters, API keys from .env
│
├── src/                            # Core source modules (all implemented from scratch)
│   ├── __init__.py
│   ├── pdf_processor.py            # Phase 2: PyMuPDF extraction, validation, page isolation
│   ├── text_cleaner.py             # Phase 3: Text normalization, hyphen repair, control char removal
│   ├── text_chunker.py             # Phase 3: Sliding-window chunking, page-isolated segments
│   ├── embeddings.py               # Phase 4: Sentence Transformers wrapper, singleton caching
│   ├── vector_store.py             # Phase 5: ChromaDB persistent store, HNSW index management
│   ├── retriever.py                # Phase 6: Semantic search, score thresholding, top-K clamping
│   ├── llm_service.py              # Phase 7: Multi-provider LLM client (Groq/Gemini/OpenAI)
│   ├── rag_pipeline.py             # Phase 7: Full RAG orchestration: retrieve → prompt → generate
│   ├── summarizer.py               # Phase 8: 8-dimension structured paper summarizer
│   ├── comparator.py               # Phase 9: Multi-paper comparison matrix engine
│   ├── insights.py                 # Phase 10: Cross-paper trend and opportunity analysis
│   └── benchmark.py                # Phase 11: Latency profiler, IR metrics, citation audit
│
├── utils/
│   ├── __init__.py
│   ├── citations.py                # Citation formatting, context assembly, deduplication
│   └── helpers.py                  # File I/O utilities: unique paths, doc ID generation, size formatting
│
├── tests/                          # Automated test suite (166 tests total)
│   ├── __init__.py
│   ├── test_imports.py             # Dependency resolution (6 tests)
│   ├── test_phase1_setup.py        # Project setup & config (4 tests)
│   ├── test_pdf_processor.py       # PDF extraction & validation (11 tests)
│   ├── test_text_cleaner.py        # Text normalization (11 tests)
│   ├── test_text_chunker.py        # Chunking engine (8 tests)
│   ├── test_embeddings.py          # Embedding generation (12 tests)
│   ├── test_vector_store.py        # ChromaDB operations (13 tests)
│   ├── test_retriever.py           # Semantic retrieval (13 tests)
│   ├── test_llm_service.py         # LLM provider client (15 tests)
│   ├── test_rag_pipeline.py        # RAG pipeline (12 tests)
│   ├── test_summarizer.py          # Summarization engine (17 tests)
│   ├── test_comparator.py          # Comparison matrix (11 tests)
│   ├── test_insights.py            # Research insights (13 tests)
│   └── test_benchmark.py           # Benchmarking module (20 tests)
│
├── docs/                           # Technical documentation
│   ├── ARCHITECTURE.md             # Module responsibilities and data flow
│   ├── RAG_WORKFLOW.md             # Detailed RAG pipeline walkthrough
│   ├── DATABASE_DESIGN.md          # ChromaDB schema and persistence design
│   ├── EVALUATION.md               # Benchmarking and evaluation methodology
│   ├── API_AND_CONFIGURATION.md    # Environment variables and configuration guide
│   └── INTERVIEW_PREPARATION.md   # 55 Q&As for technical interviews and viva
│
├── data/
│   ├── uploaded_papers/            # Uploaded PDF files (git-ignored)
│   └── processed/                  # Processed text artifacts (git-ignored)
│
├── database/
│   └── chroma_db/                  # ChromaDB persistent store (git-ignored)
│
├── .env                            # Local environment variables — NEVER commit this file
├── .env.example                    # Safe template with placeholder values only
├── .gitignore                      # Excludes .env, venv, database, model cache
├── pytest.ini                      # Pytest configuration (testpaths=tests)
├── requirements.txt                # Python dependency manifest
└── README.md                       # This file
```

---

## Installation from Scratch

### Prerequisites

- Python 3.11.x (verify with `python --version`)
- Git
- An API key from at least one of: [Groq](https://console.groq.com), [Google AI Studio](https://aistudio.google.com), or [OpenAI](https://platform.openai.com)
- Internet access for first-time model download (~90 MB for `all-MiniLM-L6-v2`)

### Step 1: Clone the Repository

```powershell
git clone https://github.com/YOUR_USERNAME/AI-Research-Paper-Intelligence.git
cd AI-Research-Paper-Intelligence
```

### Step 2: Create and Activate a Virtual Environment

```powershell
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

> **First run note:** Sentence Transformers will download the `all-MiniLM-L6-v2` model (~90 MB) automatically and cache it locally. Subsequent runs load from cache instantly.

### Step 4: Configure Environment Variables

```powershell
# Copy the template
copy .env.example .env
```

Open `.env` and fill in your API key:

```env
# Choose your LLM provider
LLM_PROVIDER=groq

# Set only the key for your chosen provider
GROQ_API_KEY=gsk_your_actual_groq_key_here

# Leave others blank or with placeholder values
GEMINI_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

### Step 5: Verify Installation

```powershell
.\venv\Scripts\pytest.exe -v
```

Expected result: `166 passed` in approximately 60–90 seconds.

### Step 6: Launch the Application

```powershell
.\venv\Scripts\streamlit.exe run app.py
```

The browser will open automatically at `http://localhost:8501`.

---

## Environment Variable Configuration

| Variable | Type | Default | Description |
|---|---|---|---|
| `LLM_PROVIDER` | string | `groq` | Active LLM provider. Must be `groq`, `gemini`, or `openai`. |
| `GROQ_API_KEY` | string | `""` | Groq API key. Get from [console.groq.com](https://console.groq.com). Free tier available. |
| `GEMINI_API_KEY` | string | `""` | Google Gemini API key. Get from [aistudio.google.com](https://aistudio.google.com). Free tier available. |
| `OPENAI_API_KEY` | string | `""` | OpenAI API key. Get from [platform.openai.com](https://platform.openai.com). Paid only. |
| `GROQ_MODEL` | string | `llama-3.3-70b-versatile` | Groq model identifier. |
| `GEMINI_MODEL` | string | `gemini-2.0-flash` | Gemini model identifier. |
| `OPENAI_MODEL` | string | `gpt-4o-mini` | OpenAI model identifier. |
| `EMBEDDING_MODEL_NAME` | string | `all-MiniLM-L6-v2` | Sentence Transformers model name. |
| `CHUNK_SIZE` | integer | `500` | Approximate word count per text chunk. |
| `CHUNK_OVERLAP` | integer | `100` | Overlap in words between adjacent chunks. |
| `UPLOAD_DIR` | path | `data/uploaded_papers` | Directory where uploaded PDFs are saved. |
| `PROCESSED_DIR` | path | `data/processed` | Directory for processed text artifacts. |
| `CHROMA_DIR` | path | `database/chroma_db` | ChromaDB persistent storage directory. |

> **Security note:** Never commit your `.env` file. It is listed in `.gitignore`. Only commit `.env.example` which contains placeholder values.

---

## How to Run the Application

```powershell
# From the project root with the virtual environment activated:
.\venv\Scripts\streamlit.exe run app.py

# Or with standard Python:
python -m streamlit run app.py
```

Navigate to `http://localhost:8501` in your browser.

---

## How to Use Each Feature

### 1. Upload Research Papers
- Select **"📄 Upload & Process Papers"** in the sidebar.
- Drag and drop one or more PDF files (text-based, not scanned images).
- The system validates the PDF, extracts page-wise text, generates embeddings, and stores them in ChromaDB.
- Each paper is assigned a unique `doc_id` based on its filename and content hash.

### 2. Semantic Question Answering (RAG)
- Select **"💬 Ask Research Questions"** in the sidebar.
- Type a natural-language question (e.g., *"What dataset was used to evaluate the model?"*).
- Optionally filter results to a specific uploaded paper.
- The system retrieves the top-K most relevant passages, assembles them into a grounded prompt, and returns an LLM-generated answer with explicit page citations.

### 3. Paper Summarization
- Select **"📋 Summarize Papers"** in the sidebar.
- Choose a paper from the dropdown.
- Select one or more of the 8 canonical academic dimensions to summarize:
  - Problem Statement, Methodology, Dataset & Experiments, Results & Performance, Limitations, Contributions, Future Work, Key Terminology
- Use **Comprehensive Mode** to generate all 8 dimensions in one pass.

### 4. Multi-Paper Comparison
- Select **"⚖️ Compare Papers"** in the sidebar.
- Select 2 to 5 papers from the multi-select dropdown.
- The system generates a side-by-side 9-dimension comparison matrix covering: Problem, Approach, Architecture, Dataset, Evaluation Metrics, Results, Limitations, Novelty, and Future Work.
- Export the matrix as a Markdown file.

### 5. Research Insights
- Select **"💡 Research Insights"** in the sidebar.
- Select 2 or more papers.
- The system analyzes: recurring problems, shared limitations, chronological evolution of approaches (when publication years are detected), author-stated future directions, and AI-inferred research opportunities.
- **Important:** Author-stated opportunities (from paper text) are clearly distinguished from AI-inferred opportunities (reasoned by the LLM beyond the text).

### 6. Performance Benchmarking
- Select **"📊 Performance Benchmarking"** in the sidebar.
- **Tab 1 — Component Latency:** Measures wall-clock time for each pipeline stage.
- **Tab 2 — Retrieval Quality:** Evaluates Precision@K, Recall@K, and MRR against test query sets.
- **Tab 3 — Citation Audit:** Validates citation structure (title existence, page bounds, lexical overlap).
- Download results as CSV or Markdown report.

---

## Database and Embedding Explanation

### Embedding Generation

The embedding model `all-MiniLM-L6-v2` transforms a text chunk into a **384-dimensional floating-point vector**. This vector captures the semantic meaning of the text — similar concepts produce geometrically close vectors regardless of exact wording.

```
"The transformer attention mechanism"  →  [0.12, -0.34, 0.08, ..., 0.21]  (384 numbers)
"Self-attention in neural networks"    →  [0.11, -0.33, 0.07, ..., 0.20]  (very close!)
"The stock market crashed in 2008"     →  [-0.45, 0.78, -0.12, ..., 0.65]  (far away)
```

Embeddings are **L₂-normalized** (unit length), which makes cosine similarity equivalent to dot product, enabling faster computation.

### ChromaDB Persistence

ChromaDB stores:
- The 384-dimensional embedding vector for each chunk
- Metadata: `document_id`, `paper_title`, `page_number`, `chunk_index`, `chunk_id`, `total_pages`
- The original text of each chunk

Data is stored to disk at `database/chroma_db/`. The database survives application restarts — uploaded papers are **not lost** when you close the browser tab or stop the Streamlit server.

### Why Cosine Similarity?

Cosine similarity measures the **angle** between two vectors, not their magnitude. This is ideal for text: two chunks about "attention mechanisms" should be similar regardless of their length. Cosine similarity values range from -1 to 1; higher means more semantically similar.

---

## Benchmarking Methodology

### Component Latency

Each pipeline stage is measured using `time.perf_counter()` (high-resolution wall-clock timer). This avoids drift from system clock adjustments and provides sub-millisecond precision.

### Information Retrieval Metrics

Given a set of test queries with known relevant documents:

**Precision@K** — What fraction of the top-K results are relevant?
```
Precision@K = |Retrieved_K ∩ Relevant| / K
```

**Recall@K** — What fraction of all relevant results appear in the top-K?
```
Recall@K = |Retrieved_K ∩ Relevant| / |Relevant|
```

**Mean Reciprocal Rank (MRR)** — How quickly does the system surface the first correct result?
```
MRR = (1/|Q|) × Σ (1 / rank_of_first_relevant_result)
```

### Citation Validity Audit (Automated)

The automated audit verifies **structural validity** only:
1. ✅ Paper title exists in the ChromaDB database
2. ✅ Page number is within bounds: `1 ≤ page ≤ total_pages`
3. ✅ Lexical overlap between cited claim and retrieved chunk text

> **Important distinction:** Automated citation checks verify **structural correctness** (does this citation point to a real page of a real paper?). They do **not** verify **semantic accuracy** (does the LLM faithfully represent what that page actually says?). Semantic verification requires human expert review.

---

## Testing Information

### Running Tests

```powershell
# Run all 166 tests with verbose output
.\venv\Scripts\pytest.exe -v

# Run a specific module
.\venv\Scripts\pytest.exe tests/test_rag_pipeline.py -v
```

### Test Distribution

| Module | Tests | Type |
|---|---|---|
| `test_imports.py` | 6 | Integration (real imports) |
| `test_phase1_setup.py` | 4 | Integration (file system) |
| `test_pdf_processor.py` | 11 | Unit + synthetic PDFs |
| `test_text_cleaner.py` | 11 | Unit |
| `test_text_chunker.py` | 8 | Unit |
| `test_embeddings.py` | 12 | Integration (real model) |
| `test_vector_store.py` | 13 | Integration (real ChromaDB) |
| `test_retriever.py` | 13 | Unit (mocked store) |
| `test_llm_service.py` | 15 | Unit (mocked API calls) |
| `test_rag_pipeline.py` | 12 | Unit (mocked LLM + retriever) |
| `test_summarizer.py` | 17 | Unit (mocked LLM + retriever) |
| `test_comparator.py` | 11 | Unit (mocked LLM + retriever) |
| `test_insights.py` | 13 | Unit (mocked LLM + retriever) |
| `test_benchmark.py` | 20 | Unit + Integration (real embeddings) |
| **Total** | **166** | |

### Test Classification

- **Unit tests (mocked):** LLM API calls, RAG pipeline, summarizer, comparator, insights, retriever. These use `unittest.mock` to simulate provider responses without real API calls.
- **Integration tests (real execution):** Embeddings (actual `all-MiniLM-L6-v2` model), ChromaDB (actual database writes/reads), PDF processing (synthetic but real PyMuPDF parsing), imports.
- **External API tests:** No tests make real LLM API calls to Groq, Gemini, or OpenAI. These are verified through manual end-to-end application usage.

### Expected Results

```
166 passed in approximately 60–90 seconds
```

---

## Known Limitations

1. **No scanned PDF support:** The platform extracts text layer from PDFs using PyMuPDF. Scanned images or photo-PDFs with no text layer will return empty extraction. OCR (e.g., Tesseract) is not integrated.

2. **LLM hallucination risk:** Even with temperature=0.0 and grounded prompts, LLMs can occasionally misrepresent retrieved context. Human review of critical answers is recommended.

3. **Context window limits:** Very large papers with many closely-matched chunks may exceed the LLM's context window. The system retrieves a fixed top-K chunks (default 5); increasing K may hit token limits.

4. **Page citation granularity:** Citations point to pages, not to line numbers or paragraphs. If a page contains multiple relevant claims, the reader must scan the page.

5. **Offline model loading:** `all-MiniLM-L6-v2` loads from local cache after the first download. The HuggingFace Hub is checked on startup; if offline, the cached version is used automatically.

6. **Single ChromaDB collection:** All papers share one ChromaDB collection (`research_papers`). Very large corpora (thousands of papers) may require collection sharding, which is not implemented.

7. **No authentication:** The Streamlit app has no login/authentication. Treat it as a local research tool, not a multi-user web service.

8. **API rate limits:** Groq (free tier), Gemini (free tier), and OpenAI all enforce rate limits. The system does not implement automatic retry with exponential backoff.

---

## Future Enhancements

1. **OCR integration** for scanned PDFs (Tesseract, Google Vision API)
2. **Multi-modal embeddings** for papers with figures, charts, and equations
3. **Automatic paper ingestion** from arXiv API by DOI or paper ID
4. **Re-ranking layer** (cross-encoder) on top of bi-encoder retrieval for higher precision
5. **User authentication** and per-user document collections
6. **Streaming LLM responses** for better UX on long answers
7. **Automatic retry with exponential backoff** for API rate limit errors
8. **Export to Word/PDF** for summaries and comparison matrices
9. **Multi-language support** using multilingual Sentence Transformer models
10. **Fine-tuning embeddings** on domain-specific scientific corpora for higher retrieval accuracy
