# ResearchMate AI – AI-Powered Research Assistant using RAG

**Your Personal AI-Powered Research Assistant**

ResearchMate AI is an end-to-end Retrieval-Augmented Generation (RAG) web application built with Python, Streamlit, PyMuPDF, Sentence Transformers, ChromaDB, SQLite, and the Groq API. It gives students, researchers, and engineers a dark-themed conversational workspace to upload academic PDFs, ask grounded research questions, generate structured summaries, compare multiple papers side by side, discover research gaps, draft literature reviews, inspect methodologies, and copy clean formatted answers with collapsible **Sources & References**.

Every core stage — PDF parsing, text cleaning, page-isolated chunking, vector embedding, semantic retrieval, prompt grounding, and source aggregation — is implemented directly in modular Python without heavy black-box orchestration frameworks.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Project Objectives](#project-objectives)
4. [Key Features](#key-features)
5. [Technology Stack](#technology-stack)
6. [System Architecture](#system-architecture)
7. [RAG Workflow Explained Step by Step](#rag-workflow-explained-step-by-step)
8. [Project Folder Structure](#project-folder-structure)
9. [Installation and Setup Instructions (Windows)](#installation-and-setup-instructions-windows)
10. [Environment Variable Configuration](#environment-variable-configuration)
11. [How to Run the Application](#how-to-run-the-application)
12. [How to Use ResearchMate AI](#how-to-use-researchmate-ai)
13. [The Seven Research Tabs](#the-seven-research-tabs)
14. [Authentication and Conversation Management](#authentication-and-conversation-management)
15. [Database and Vector Storage Overview](#database-and-vector-storage-overview)
16. [Testing and Verification](#testing-and-verification)
17. [Application Screenshots](#application-screenshots)
18. [Current Limitations](#current-limitations)
19. [Future Enhancements](#future-enhancements)
20. [Author and Repository](#author-and-repository)

---

## Project Overview

Academic PDFs are dense, lengthy, and difficult to synthesize across multiple papers at once. **ResearchMate AI** turns uploaded PDFs into a persistent, searchable research workspace behind a clean ChatGPT-inspired dark interface:

- Users register and sign in with SQLite-backed accounts (`Create Account` / `Login`).
- PDFs attached directly inside the chat input are automatically validated, processed, embedded (`all-MiniLM-L6-v2`), and indexed into ChromaDB behind the scenes.
- Answers across all research tabs stay clean and copy-ready — avoiding repetitive inline `[Filename.pdf, Page X]` tags and redundant `"Not explicitly stated..."` filler — while preserving accurate, deduplicated page ranges inside a collapsible **Sources & References** section.

---

## Problem Statement

Researchers and students reviewing multiple scientific papers frequently run into the same bottlenecks:

- Keyword search misses conceptually related explanations expressed in different terminology.
- Reading, summarizing, and cross-comparing methodologies, datasets, results, and limitations across multiple PDFs is slow and error-prone.
- Generic AI responses often hallucinate facts, lose source traceability, or clutter paragraphs with repetitive citations that are awkward to copy into reports or assignments.
- Single-session prototypes lose chat history, uploaded paper links, and generated analyses across restarts or mix data without user isolation.

ResearchMate AI addresses these gaps through semantic vector retrieval, deterministic (`temperature=0.0`) Groq LLM synthesis, intelligent source aggregation, clean copy-ready formatting, and SQLite persistence per user account.

---

## Project Objectives

1. **Automated End-to-End Ingestion:** Process uploaded research PDFs automatically in the background without exposing technical chunking or vector database steps in the UI.
2. **Grounded RAG Question Answering:** Answer user questions strictly from retrieved paper passages with conversation history support for follow-up queries.
3. **Clean, Copy-Ready Academic Outputs:** Structure responses with headings, lists, and comparison tables, paired with a one-click **Copy Answer** button that excludes source metadata and UI labels.
4. **Accurate Source Consolidation:** Preserve document IDs and page metadata internally and render deduplicated, sorted page ranges (e.g., `Pages 3–4`) in **Sources & References**.
5. **Seven Dedicated Research Workflows:** Provide independent tabs for Chat, Summary, Comparison, Literature Review, Research Gaps, Methodology, and Key Findings.
6. **Persistent Accounts & Data Isolation:** Store user credentials securely with PBKDF2-SHA256 hashing in SQLite and isolate conversations, attached papers, and saved tab results per user.

---

## Key Features

- **Account Registration & Authentication:** Full `Create Account` and `Login` flow (login by username or email, show/hide password toggle, salted PBKDF2-SHA256 password hashing).
- **Direct Chat PDF Attachment:** Attach single or multiple PDFs using the `+` control inside the bottom chat bar with automatic status feedback and duplicate-upload protection.
- **Clean, Structured Answers:** Adaptive formatting (headings, bullet/numbered lists, tables) without repetitive inline filename/page clutter or redundant missing-information disclaimers.
- **Collapsible `Sources & References`:** Aggregates retrieved chunks per paper, removes duplicate pages, combines consecutive pages into ranges, and hides empty reference sections.
- **One-Click `Copy Answer`:** Copies formatted rich HTML (for Word/Google Docs) and formatted plain text containing only the answer body.
- **Seven Dedicated Research Tabs:** Independent views for Chat, Summary, Comparison, Literature Review, Research Gaps, Methodology, and Key Findings, with automatic outdated-result alerts when attached papers change.
- **Persistent User-Scoped Workspaces:** Reopen previous conversations from the sidebar, start a fresh empty `New Research Chat` on every login, or delete conversations safely.
- **Professional Dark Theme:** Consistent dark navy/charcoal UI (`#111827` / `#1F2937` / `#273449` with `#2563EB` accents) across authentication and all seven workspace tabs.

---

## Technology Stack

| Layer | Technology | Purpose in ResearchMate AI |
|---|---|---|
| **Language** | Python 3.11+ | Core application, pipelines, and utilities |
| **Frontend UI** | Streamlit | Conversational dark UI, tabs, sidebar, bottom chat input, clipboard button |
| **PDF Processing** | PyMuPDF (`fitz`) | Page-wise text extraction, corruption/encryption/scanned-PDF checks |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) | 384-dimensional L₂-normalized semantic vectors |
| **Vector Store** | ChromaDB (persistent local) | Cosine-similarity HNSW index and document metadata storage |
| **LLM Inference** | Groq API (`groq`, default `openai/gpt-oss-120b`) | Deterministic (`temperature=0.0`) grounded academic synthesis |
| **Relational Database** | SQLite (`sqlite3`) | User accounts, conversations, chat messages, attachments, and tab results |
| **Data Processing** | Pandas | Multi-paper comparison matrix representation |
| **Configuration** | `python-dotenv` | Environment variable management via `.env` |
| **Testing** | Pytest | Automated unit and integration test suite |
| **Version Control** | Git & GitHub | Source control and repository hosting |

---

## System Architecture

```mermaid
flowchart TD
    UI["Streamlit Dark UI (app.py)<br/>Login / Create Account · Sidebar · 7 Research Tabs"]

    subgraph AuthPersist["Authentication & Relational Persistence (SQLite)"]
        Auth["Auth Service (src/auth.py)<br/>PBKDF2-SHA256 Hashing"]
        SQLite[("SQLite DB (database/conversations.db)<br/>users · conversations · messages<br/>conversation_documents · conversation_results")]
        Auth <--> SQLite
    end

    subgraph Ingestion["Automatic PDF Ingestion (DocumentManager)"]
        Upload["Chat PDF Upload"] --> PDFProc["PDFProcessor (PyMuPDF)<br/>Page-wise text + page numbers"]
        PDFProc --> Cleaner["TextCleaner<br/>Whitespace & hyphen repair"]
        Cleaner --> Chunker["TextChunker<br/>Page-isolated chunks + overlap"]
        Chunker --> Embedder["EmbeddingService<br/>all-MiniLM-L6-v2 (384-dim vectors)"]
        Embedder --> Chroma[("ChromaDB (database/chroma_db/)<br/>Persistent cosine vector store")]
    end

    subgraph Synthesis["Retrieval, Synthesis & Formatting"]
        Retriever["Retriever (src/retriever.py)<br/>Top-K & balanced multi-paper search"]
        Chroma -.-> Retriever
        Retriever --> Engines["Research Engines<br/>RAGPipeline · PaperSummarizer · PaperComparator<br/>ResearchInsightsEngine · ResearchToolsEngine"]
        Engines --> LLM["Groq LLM (src/llm_service.py)<br/>openai/gpt-oss-120b (temp=0.0)"]
        LLM --> Formatter["AnswerFormatter & Citation Aggregator<br/>Clean body · Deduped page ranges"]
    end

    UI <--> Auth
    UI --> Upload
    UI --> Engines
    Formatter --> UI
    UI <--> SQLite
```

---

## RAG Workflow Explained Step by Step

1. **PDF Ingestion & Page Isolation:** When you attach a PDF in Chat, `DocumentManager` validates the file (rejecting invalid, corrupted, password-protected, or scanned image-only PDFs), extracts text page by page with PyMuPDF, cleans formatting artifacts, and splits text into overlapping chunks (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200` characters) without crossing page boundaries.
2. **Vector Indexing:** `EmbeddingService` converts each chunk into a 384-dimensional L₂-normalized vector via `all-MiniLM-L6-v2` and stores it in ChromaDB alongside `document_id`, `paper_title`, `page_number`, and `chunk_index` metadata.
3. **Query Contextualization & Semantic Search:** When you ask a question (including short follow-ups), `RAGPipeline` contextualizes the query using recent chat history and embeds it into the same 384-dimensional vector space. `Retriever` retrieves the top-K relevant passages filtered strictly to the PDFs attached to the active conversation (using balanced retrieval across multiple papers).
4. **Grounded Prompting & Groq Synthesis:** Retrieved passages are assembled with source metadata (`build_rag_context`) and sent to the Groq LLM (`openai/gpt-oss-120b`, `temperature=0.0`) with instructions to answer exclusively from the context, avoid filler disclaimers for absent optional details, and keep prose clean.
5. **Post-Processing & Source Aggregation:** `clean_answer_markdown` removes any stray inline `[Filename.pdf, Page X]` tags or trailing duplicate reference lists, while `extract_citations` and `aggregate_source_references` group verified sources by document ID, deduplicate pages, and merge consecutive pages into clean ranges (for example, `Pages 3–4`) inside the collapsible **Sources & References** section.
6. **Clean Copy Output:** Clicking **Copy Answer** exports the formatted answer body (rich HTML + clean plain text) without source metadata or UI elements.

---

## Project Folder Structure

```text
AI-Research-Paper-Intelligence/
├── app.py                                   # Main Streamlit app (auth gate, dark UI, Chat & 7 tabs)
├── pytest.ini                               # Pytest configuration (testpaths = tests)
├── requirements.txt                         # Python package dependencies
├── .env.example                             # Environment variable template (placeholders only)
├── .gitignore                               # Excludes .env, venv/, databases, uploaded PDFs, caches
├── README.md                                # Project documentation
│
├── .streamlit/
│   └── config.toml                          # Streamlit dark theme configuration
│
├── config/
│   └── settings.py                          # Paths, chunking, embedding, and Groq settings
│
├── src/
│   ├── __init__.py
│   ├── auth.py                              # User registration, login, PBKDF2-SHA256 verification
│   ├── conversation_store.py                # SQLite schema & user-scoped persistence
│   ├── document_manager.py                  # Automated PDF ingestion & validation orchestrator
│   ├── pdf_processor.py                     # PyMuPDF extraction & PDF error detection
│   ├── text_cleaner.py                      # Academic text cleaning & watermark removal
│   ├── text_chunker.py                      # Sliding-window, page-isolated chunking
│   ├── embeddings.py                        # Sentence Transformers wrapper (all-MiniLM-L6-v2)
│   ├── vector_store.py                      # Persistent ChromaDB storage & queries
│   ├── retriever.py                         # Semantic & balanced multi-document retrieval
│   ├── llm_service.py                       # LLM client integration (Groq active)
│   ├── rag_pipeline.py                      # Conversational RAG Q&A orchestration
│   ├── summarizer.py                        # 8-dimension structured paper summarizer
│   ├── comparator.py                        # Multi-paper comparison matrix engine
│   ├── insights.py                          # Cross-paper research gaps & trends engine
│   ├── research_tools.py                    # Literature review, methodology explainer, quiz, exports
│   └── benchmark.py                         # Developer benchmarking & IR metrics utilities
│
├── utils/
│   ├── __init__.py
│   ├── answer_formatter.py                  # Clean markdown formatting, HTML/plain copy converters
│   ├── citations.py                         # Context assembly, citation extraction, page-range aggregation
│   └── helpers.py                           # Safe filenames & deterministic document ID hashing
│
├── docs/                                    # Technical & interview documentation
│   ├── ARCHITECTURE.md
│   ├── RAG_WORKFLOW.md
│   ├── DATABASE_DESIGN.md
│   ├── EVALUATION.md
│   ├── API_AND_CONFIGURATION.md
│   └── INTERVIEW_PREPARATION.md
│
├── tests/                                   # Automated test suite (220 tests across 20 files)
│   └── test_*.py
│
├── data/
│   ├── uploaded_papers/                     # Local PDF workspace directory (git-ignored)
│   └── processed/                           # Local processed artifacts directory (git-ignored)
│
└── database/                                # Local SQLite & ChromaDB storage (git-ignored)
```

---

## Installation and Setup Instructions (Windows)

### Prerequisites

- **Python 3.11+** (`python --version`)
- **Git** (`git --version`)
- A **Groq API key** from [console.groq.com](https://console.groq.com)
- Internet access on first run to download the `all-MiniLM-L6-v2` embedding model (~90 MB)

### Step-by-Step Setup (PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/madhushreer56-spec/AI-Research-Paper-Intelligence.git
   cd AI-Research-Paper-Intelligence
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Create your `.env` file from the template:**
   ```powershell
   copy .env.example .env
   ```
   Open `.env` in an editor and set your Groq API key (`GROQ_API_KEY`).

---

## Environment Variable Configuration

Update `.env` locally with your Groq credentials (never commit `.env` to GitHub — it is excluded by `.gitignore`):

```env
LLM_PROVIDER=groq
GROQ_MODEL=openai/gpt-oss-120b
GROQ_API_KEY=your_groq_api_key_here

EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

UPLOAD_DIR=data/uploaded_papers
PROCESSED_DIR=data/processed
CHROMA_DIR=database/chroma_db
CONVERSATION_DB_PATH=database/conversations.db
```

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `groq` | Active LLM backend provider (`groq`). |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Default Groq model identifier used across Chat and all analysis tabs. |
| `GROQ_API_KEY` | `""` | Your personal Groq API key. |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence Transformers embedding model (384 dimensions). |
| `CHUNK_SIZE` | `1000` | Target character length per text chunk. |
| `CHUNK_OVERLAP` | `200` | Character overlap between consecutive chunks on the same page. |
| `UPLOAD_DIR` | `data/uploaded_papers` | Folder for uploaded paper staging. |
| `PROCESSED_DIR` | `data/processed` | Folder for processed artifacts. |
| `CHROMA_DIR` | `database/chroma_db` | Local persistent ChromaDB vector directory. |
| `CONVERSATION_DB_PATH` | `database/conversations.db` | Local SQLite database storing users, chats, and results. |

---

## How to Run the Application

From the project root directory in PowerShell:

```powershell
.\venv\Scripts\streamlit.exe run app.py
```

Open your browser at:

```text
http://localhost:8501
```

---

## How to Use ResearchMate AI

1. **Create an Account & Sign In:** On first launch, switch to **Create Account**, fill in your Full Name, Email Address, Username, and Password, and submit. Once redirected to **Login**, sign in using either your username or email address and password.
2. **Upload PDFs in Chat:** In the **Chat** tab, click the `+` attachment button inside the bottom input bar to upload one or multiple text-based PDF research papers. Wait briefly until the attachment chips display `Ready`.
3. **Ask Questions & Follow Up:** Type natural-language research questions in the bottom chat box. ResearchMate AI uses conversation history for follow-ups and displays grounded answers, a **Copy Answer** button, and a collapsible **Sources & References** section.
4. **Explore Any Research Tab:** Click any tab in the top navigation bar (**Summary**, **Comparison**, **Literature Review**, **Research Gaps**, **Methodology**, **Key Findings**) to view or generate dedicated analysis for the papers attached to your current chat.
5. **Manage Conversations & Detach Papers:** Use `+ New Chat` in the sidebar to start a fresh thread, select saved conversations to resume them, click `✕` on a paper chip or sidebar chat to remove it, or click **Logout** when finished.

---

## The Seven Research Tabs

| Tab | Purpose | Paper Requirement |
|---|---|---|
| **1. Chat** | Conversational Q&A over attached PDFs with follow-up context, `Copy Answer`, and `Sources & References`. | 1+ uploaded PDFs |
| **2. Summary** | Generates an Executive Summary plus structured academic dimensions (Problem & Objective, Methodology, Models & Algorithms, Dataset, Experiments & Results, Contributions, Limitations, Future Scope). | 1+ uploaded PDFs |
| **3. Comparison** | Produces a side-by-side Markdown comparison matrix along with Common Approaches, Methodological Differences, and Research Gaps. | 2+ uploaded PDFs |
| **4. Literature Review** | Synthesizes a connected academic literature review covering overview, paper-wise contributions, methodological comparison, consensus, limitations, gaps, and trajectory. | 1+ uploaded PDFs |
| **5. Research Gaps** | Identifies recurring challenges and separates explicitly author-stated limitations/future directions from AI-inferred research opportunities. | 1+ PDFs (cross-paper trends with 2+) |
| **6. Methodology** | Breaks down the core concept, processing pipeline, key algorithms/equations, inputs/outputs, and architectural strengths and trade-offs. | 1+ uploaded PDFs |
| **7. Key Findings** | Extracts major empirical results, evaluation metrics, and primary scientific contributions across the attached paper(s). | 1+ uploaded PDFs |

Each tab persists its generated output per conversation in SQLite and automatically warns you with a **Regenerate Now** option if you add or remove attached papers after generation.

---

## Authentication and Conversation Management

- **SQLite `users` Table:** Accounts are persisted in `database/conversations.db` (`user_id`, `full_name`, `email` unique, `username` unique, salted PBKDF2-SHA256 `password_hash`, `created_at`). Passwords are never stored or logged in plaintext.
- **Validation & Security:** Registration enforces required fields, email syntax, valid usernames (`3–32` chars), minimum password complexity (8+ characters with uppercase, lowercase, and numeric characters), password confirmation, and case-insensitive email/username uniqueness.
- **Fresh Workspace on Login:** Every login automatically opens a fresh, empty `New Research Chat` rather than jumping into an old thread, while keeping all your prior conversations accessible in the sidebar.
- **Strict User Data Isolation:** All SQLite queries (`conversations`, `messages`, `conversation_documents`, `conversation_results`, `saved_insights`) filter by the authenticated `user_id` so one user cannot view, mutate, or delete another user's research data.
- **Logout & Reload Safety:** Clicking **Logout** or performing a hard browser reload clears active session authentication keys and locks the workspace until re-authenticated, while leaving accounts and saved conversations intact on disk.

---

## Database and Vector Storage Overview

ResearchMate AI uses two complementary local stores under `database/`:

1. **SQLite (`database/conversations.db`)** — Managed by `ConversationStore` (`src/conversation_store.py`):
   - `users`: Registered user accounts and PBKDF2-SHA256 hashes.
   - `conversations`: User-owned chat sessions (`user_id`, `title`, timestamps).
   - `messages`: Ordered chat turns with serialized `citations` metadata and duplicate suppression.
   - `conversation_documents`: Maps attached ChromaDB `document_id`s to specific conversations.
   - `conversation_results`: Stores independent results per tab (`summary`, `comparison`, `literature_review`, `research_gaps`, `methodology`, `key_findings`) alongside source `document_ids` for staleness detection.
   - `saved_insights`: User-scoped saved insights storage.

2. **ChromaDB (`database/chroma_db/`)** — Managed by `VectorStore` (`src/vector_store.py`):
   - Collection `research_papers` configured for cosine similarity (`hnsw:space: cosine`).
   - Stores 384-dimensional L₂-normalized float embeddings paired with chunk text and page-level metadata (`document_id`, `paper_title`, `page_number`, `chunk_index`, `chunk_id`, `total_pages`).
   - When a paper is detached or a conversation is deleted, vectors in ChromaDB are removed only if no other conversation still references that `document_id`.

---

## Testing and Verification

### Run Compilation and Full Test Suite

```powershell
.\venv\Scripts\python.exe -m compileall -q app.py config src utils tests
.\venv\Scripts\pytest.exe -v
```

### Latest Verified Test Run

- **Command:** `.\venv\Scripts\pytest.exe -v --tb=short`
- **Result:** **220 passed, 0 failed, 0 skipped** in `149.36s` (Python `3.11.6`, `pytest 9.2.0`)

| Test File | Tests | Scope |
|---|---|---|
| `tests/test_answer_quality_and_sources.py` | 9 | Answer cleaning, citation aggregation, page ranges, Copy Answer, missing-info logic |
| `tests/test_audit_fixes.py` | 13 | Multi-turn history, literature review, deduplication, balanced retrieval, isolation |
| `tests/test_auth_and_results.py` | 10 | Registration, duplicate checks, username/email login, restart persistence, user isolation |
| `tests/test_benchmark.py` | 20 | Latency profiling, Precision@K, Recall@K, MRR, citation bounds |
| `tests/test_comparator.py` | 11 | Multi-paper comparison matrix & error propagation (mocked LLM/retriever) |
| `tests/test_conversation_store.py` | 6 | SQLite conversation, message, and insight CRUD |
| `tests/test_document_manager.py` | 7 | End-to-end PDF ingestion, scanned/encrypted rejection, deletion |
| `tests/test_embeddings.py` | 12 | Real `all-MiniLM-L6-v2` 384-dim embeddings & normalization |
| `tests/test_imports.py` | 6 | Dependency imports check |
| `tests/test_insights.py` | 13 | Cross-paper trends, year detection, author-stated vs AI-inferred separation |
| `tests/test_llm_service.py` | 19 | LLM client validation, config, and mocked error handling |
| `tests/test_pdf_processor.py` | 11 | PyMuPDF parsing, page preservation, empty/corrupted/encrypted checks |
| `tests/test_phase1_setup.py` | 4 | Directory & configuration validation |
| `tests/test_rag_pipeline.py` | 12 | RAG prompt, retrieval, citation extraction, zero-context handling |
| `tests/test_research_tools.py` | 5 | Literature review, methodology explainer, quiz, export formatting |
| `tests/test_retriever.py` | 13 | Similarity ranking, filtering, threshold & failure handling |
| `tests/test_summarizer.py` | 17 | 8-dimension & executive summarization (mocked LLM/retriever) |
| `tests/test_text_chunker.py` | 8 | Sliding-window chunking, overlap, page isolation |
| `tests/test_text_cleaner.py` | 11 | Whitespace, hyphen repair, math/code preservation |
| `tests/test_vector_store.py` | 13 | Real ChromaDB persistence, upsert, search, delete |
| **Total** | **220** | **220 passed, 0 failed, 0 skipped** |

> Automated RAG/LLM tests mock external API calls; live Groq API Q&A, Summary, Comparison, Literature Review, Research Gaps, Methodology, and Key Findings were additionally verified manually against real uploaded PDFs in the running Streamlit app.

---

## Application Screenshots

### Login / Create Account
Secure SQLite-backed authentication interface with **Login** and **Create Account** options in the dark academic theme.

![Login / Create Account](Screenshots/login.png)

### Main Chat Interface
Conversational RAG workspace with direct PDF attachment inside the chat bar, structured answers, **Copy Answer**, and collapsible **Sources & References**.

![Main Chat Interface](Screenshots/chat.png)

### Research Paper Summary
Structured paper summary presenting executive overview and technical dimensions cleanly without repetitive inline citation clutter.

![Research Paper Summary](Screenshots/summary.png)

### Research Paper Comparison
Side-by-side multi-paper comparison matrix contrasting methodologies, models, datasets, results, differences, and research gaps.

![Research Paper Comparison](Screenshots/comparison.png)

### Research Literature Review
Connected academic synthesis across uploaded papers with clean section headings, copy-ready formatting, and consolidated references.

![Research Literature Review](Screenshots/literature_review.png)

---

## Current Limitations

1. **No OCR for Scanned PDFs:** Papers that contain only scanned page images without an embedded text layer raise a clear warning instead of extracting text.
2. **Page-Level Citation Granularity:** References track paper titles and page numbers/ranges rather than paragraph or bounding-box coordinates.
3. **Browser Reload Requires Re-Login:** Session authentication resides in Streamlit `st.session_state`, so a hard browser refresh returns to the Login screen (registered accounts, chats, and indexed PDFs remain persisted on disk).
4. **Groq Context & Rate Limits:** Very large multi-paper comparisons are bounded by retrieved chunk budgets and Groq API rate limits.
5. **Clipboard iframe Permissions:** The **Copy Answer** component relies on browser Clipboard API / fallback copy support inside Streamlit's HTML component frame.
6. **Human Verification for Academic Claims:** Although grounding prompts and `temperature=0.0` minimize hallucinations, researchers should verify critical claims directly against the cited pages in the original PDFs.

---

## Future Enhancements

- OCR pipeline support (e.g., Tesseract) for scanned image-only academic PDFs.
- Downloadable formatted **PDF** and **DOCX** exports directly from each research tab alongside **Copy Answer**.
- Clickable page-preview drawer to inspect the exact source PDF page next to **Sources & References**.
- Automatic citation import via arXiv ID or DOI.
- Cross-encoder re-ranking on top of `all-MiniLM-L6-v2` vector retrieval for higher precision on large paper collections.
- Token-streaming LLM responses in Chat and long-form synthesis tabs.

---

## Author and Repository

- **Author:** `madhushreer56-spec` (`madhushree.r56@gmail.com`)
- **GitHub Repository:** [https://github.com/madhushreer56-spec/AI-Research-Paper-Intelligence](https://github.com/madhushreer56-spec/AI-Research-Paper-Intelligence)
- **Additional Documentation:** See the [docs/](docs/) folder for detailed technical references ([ARCHITECTURE.md](docs/ARCHITECTURE.md), [RAG_WORKFLOW.md](docs/RAG_WORKFLOW.md), [DATABASE_DESIGN.md](docs/DATABASE_DESIGN.md), [EVALUATION.md](docs/EVALUATION.md), [API_AND_CONFIGURATION.md](docs/API_AND_CONFIGURATION.md), and [INTERVIEW_PREPARATION.md](docs/INTERVIEW_PREPARATION.md)).
