# AI Research Paper Intelligence Platform

An end-to-end, modular, placement-ready AI platform designed to extract, vectorize, analyze, summarize, and compare scientific research papers using **Retrieval-Augmented Generation (RAG)**.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Document Ingestion"]
        PDF[Research Paper PDFs] --> PyMuPDF[PyMuPDF / fitz Extractor]
        PyMuPDF --> Cleaner[Text Cleaner & Normalizer]
        Cleaner --> Chunker[Sliding Window Text Chunker]
    end

    subgraph Vectorization["2. Embedding & Storage"]
        Chunker --> SBERT[Sentence Transformers: all-MiniLM-L6-v2]
        SBERT --> ChromaDB[(ChromaDB Persistent Store)]
    end

    subgraph Retrieval["3. Semantic Retrieval"]
        UserQuery[User Research Query] --> QueryEmbed[Vectorize Query]
        QueryEmbed --> SimilaritySearch[Cosine / L2 Similarity Search]
        ChromaDB -.-> SimilaritySearch
        SimilaritySearch --> RankedChunks[Top-K Context Chunks + Page Metadata]
    end

    subgraph Generation["4. LLM Synthesis & Grounding"]
        RankedChunks --> PromptTemplate[Grounded Prompt Template]
        UserQuery --> PromptTemplate
        PromptTemplate --> LLM[Configured LLM: Groq / Gemini / OpenAI]
        LLM --> CitedResponse[Grounded Answer with Page Citations]
    end
```

---

## 🛠️ Technology Stack

- **Language:** Python 3.11+
- **Frontend Framework:** Streamlit
- **PDF Extraction:** PyMuPDF (fitz)
- **Embedding Model:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Database:** ChromaDB (Local persistent vector database)
- **LLM Providers:** Groq (`llama-3.3-70b-versatile`), Google Gemini (`gemini-2.0-flash`), or OpenAI (`gpt-4o-mini`) via environment variables
- **Testing & Verification:** Pytest
- **Data & Config:** Pandas, python-dotenv

---

## 📁 Project Folder Structure

```text
AI-Research-Paper-Intelligence/
│
├── app.py                     # Streamlit application dashboard & navigation
├── config/
│   └── settings.py            # Centralized settings, directory paths & hyperparameters
│
├── data/
│   ├── uploaded_papers/       # Destination for uploaded PDF files
│   └── processed/             # Extracted text artifacts & metadata cache
│
├── database/
│   └── chroma_db/             # Local ChromaDB persistent vector database
│
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py       # (Phase 2) PyMuPDF extraction
│   ├── text_cleaner.py        # (Phase 3) Text sanitization & normalization
│   ├── text_chunker.py        # (Phase 3) Overlapping chunking engine
│   ├── embeddings.py          # (Phase 4) Sentence Transformers wrapper
│   ├── vector_store.py        # (Phase 5) ChromaDB collection manager
│   ├── retriever.py           # (Phase 5) Top-K semantic retriever
│   ├── llm_service.py         # (Phase 6) Multi-provider LLM API client
│   ├── rag_pipeline.py        # (Phase 6) Orchestrated RAG Q&A pipeline
│   ├── summarizer.py          # (Phase 8) 8-dimension structured summarizer
│   └── paper_comparator.py    # (Phase 9) Multi-paper comparative matrix
│
├── utils/
│   ├── citations.py           # Citation formatting & verification helpers
│   └── helpers.py             # File I/O and display utilities
│
├── tests/
│   ├── test_imports.py        # Dependency resolution tests
│   ├── test_phase1_setup.py   # Project setup & config tests
│   ├── test_pdf_processor.py  # (Phase 2) PDF processor tests
│   ├── test_chunker.py        # (Phase 3) Chunker tests
│   └── test_retriever.py      # (Phase 5) Vector retrieval tests
│
├── .env                       # Local environment variables (git-ignored)
├── .env.example               # Environment template
├── .gitignore                 # Git ignore rules
├── requirements.txt           # Python dependency manifest
└── README.md                  # Project documentation
```

---

## ⚡ Quickstart & Setup

### 1. Prerequisites
- Python 3.11.x (Installed and available on PATH)
- Git

### 2. Environment Setup
```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Verify dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy `.env.example` to `.env` and configure your API key:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
# Or:
# LLM_PROVIDER=gemini
# GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Run Verification Tests
```powershell
pytest -v
```

### 5. Launch the Application
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.
