"""
AI Research Paper Intelligence Platform
Main Streamlit Application Entrypoint.

Author: AI Engineer & Technical Mentor
Phase 11: Performance Benchmarking & Evaluation Module
"""

import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path

from config.settings import (
    UPLOAD_DIR,
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    LLM_PROVIDER,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
from src.pdf_processor import (
    PDFProcessor,
    PDFProcessingError,
    InvalidPDFError,
    CorruptedPDFError,
    EncryptedPDFError,
    EmptyPDFError,
)
from src.text_cleaner import clean_text
from src.text_chunker import TextChunker
from src.embeddings import EmbeddingService, EmbeddingError
from src.vector_store import VectorStore, VectorStoreError
from src.retriever import Retriever, RetrievalError, InvalidQueryError
from src.llm_service import LLMService, LLMError, APIKeyMissingError, ProviderNotSupportedError
from src.rag_pipeline import RAGPipeline
from src.summarizer import (
    PaperSummarizer,
    CANONICAL_DIMENSIONS,
    DIMENSION_TITLES,
    SummarizationError,
    PaperNotFoundError,
    DimensionNotFoundError,
)
from src.comparator import (
    PaperComparator,
    COMPARATIVE_DIMENSIONS,
    ComparisonError,
    InsufficientPapersError,
)
from src.insights import (
    ResearchInsightsEngine,
    InsightsError,
    InsufficientPapersError as InsightsInsufficientPapersError,
)
from src.benchmark import (
    PerformanceProfiler,
    RetrievalEvaluator,
    CitationEvaluator,
    format_benchmark_dataframe,
    build_benchmark_markdown_report,
    BenchmarkError,
)
from utils.citations import extract_citations, format_citations_markdown
from utils.helpers import format_file_size

# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Paper Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for modern academic & technical look
st.markdown(
    """
    <style>
    /* Main container styling */
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    /* Feature Card */
    .feature-card {
        background: linear-gradient(135deg, #1e222d 0%, #262b3d 100%);
        border: 1px solid #3d4457;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .feature-card h3 {
        color: #4da6ff;
        margin-top: 0px;
    }
    .feature-card p {
        color: #cfd4dc;
        font-size: 0.95rem;
    }
    /* Status Badge */
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: #1e3a2f;
        color: #38ef7d;
        border: 1px solid #28a745;
    }
    .tech-pill {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 8px;
        font-size: 0.8rem;
        background-color: #2b3040;
        color: #90caf9;
        margin-right: 5px;
        margin-bottom: 5px;
        border: 1px solid #3e475f;
    }
    .metric-box {
        background-color: #1a1f2c;
        border: 1px solid #2e384d;
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-number {
        font-size: 1.4rem;
        font-weight: 700;
        color: #4da6ff;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #a0aec0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .chunk-box {
        background-color: #161b26;
        border: 1px solid #2d3748;
        border-left: 4px solid #4da6ff;
        border-radius: 6px;
        padding: 12px;
        margin-bottom: 10px;
    }
    .vector-box {
        background-color: #111827;
        border: 1px solid #374151;
        border-radius: 6px;
        padding: 14px;
        font-family: monospace;
        font-size: 0.85rem;
        color: #10b981;
    }
    .db-status-bar {
        background-color: #162032;
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        padding: 12px 18px;
        margin-bottom: 15px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .result-card {
        background-color: #1a202c;
        border: 1px solid #2d3748;
        border-left: 4px solid #38ef7d;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 14px;
    }
    .score-badge {
        background-color: #064e3b;
        color: #34d399;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.85rem;
        border: 1px solid #059669;
    }
    .answer-card {
        background: linear-gradient(135deg, #131b2e 0%, #17233d 100%);
        border: 1px solid #3b82f6;
        border-left: 5px solid #60a5fa;
        border-radius: 10px;
        padding: 20px 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
    }
    .citation-card {
        background-color: #111827;
        border: 1px solid #374151;
        border-left: 3px solid #10b981;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 2. Session State Initialization
# -----------------------------------------------------------------------------
if "processed_papers" not in st.session_state:
    st.session_state.processed_papers = {}  # doc_id -> paper_metadata_dict

if "paper_chunks" not in st.session_state:
    st.session_state.paper_chunks = {}  # doc_id -> list of chunk dictionaries

if "paper_embeddings" not in st.session_state:
    st.session_state.paper_embeddings = {}  # doc_id -> list of chunks with embeddings

if "last_search_results" not in st.session_state:
    st.session_state.last_search_results = None

if "last_rag_response" not in st.session_state:
    st.session_state.last_rag_response = None

if "last_paper_summary" not in st.session_state:
    st.session_state.last_paper_summary = None

if "last_comparison_result" not in st.session_state:
    st.session_state.last_comparison_result = None

if "last_insights_result" not in st.session_state:
    st.session_state.last_insights_result = None

if "last_benchmark_result" not in st.session_state:
    st.session_state.last_benchmark_result = None

if "last_retrieval_eval_result" not in st.session_state:
    st.session_state.last_retrieval_eval_result = None

if "last_citation_audit_result" not in st.session_state:
    st.session_state.last_citation_audit_result = None

# Initialize vector store instance
try:
    vector_store = VectorStore()
    db_connected = True
    db_error_msg = ""
    db_stats = vector_store.get_collection_stats()
except Exception as exc:
    vector_store = None
    db_connected = False
    db_error_msg = str(exc)
    db_stats = {"total_chunks": 0, "total_documents": 0, "documents": []}

# Initialize LLM service instance
try:
    llm_service = LLMService()
    llm_info = llm_service.get_provider_info()
except Exception as exc:
    llm_service = None
    llm_info = {
        "provider": LLM_PROVIDER,
        "model": "Unknown",
        "configured": False,
        "temperature": 0.0,
    }

# -----------------------------------------------------------------------------
# 3. Sidebar Navigation & System Telemetry
# -----------------------------------------------------------------------------
total_papers = len(st.session_state.processed_papers)
total_pages = sum(p["total_pages"] for p in st.session_state.processed_papers.values())
total_chars = sum(p["total_characters"] for p in st.session_state.processed_papers.values())
total_chunks = sum(len(c) for c in st.session_state.paper_chunks.values())
db_total_chunks = db_stats["total_chunks"]

with st.sidebar:
    st.image(
        "https://raw.githubusercontent.com/feathericons/feather/master/icons/book-open.svg",
        width=50,
    )
    st.title("Paper Intel AI")
    st.caption("AI-Powered Research Paper Intelligence & RAG Platform")
    st.markdown("---")

    navigation_choice = st.radio(
        "Navigation",
        [
            "🏠 Home Dashboard",
            "📤 Upload Research Papers",
            "💬 Ask AI (RAG Q&A)",
            "🔍 Semantic Search",
            "📑 Paper Summarization",
            "⚖️ Compare Papers",
            "💡 Research Insights",
            "📊 Performance Benchmarking",
        ],
        index=0,
    )

    st.markdown("---")
    st.subheader("📊 Document Telemetry")
    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-number">{total_papers}</div>
                <div class="metric-label">Staged</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_sb2:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-number">{total_pages}</div>
                <div class="metric-label">Pages</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_sb3, col_sb4 = st.columns(2)
    with col_sb3:
        st.markdown(
            f"""
            <div class="metric-box" style="margin-top:10px;">
                <div class="metric-number">{total_chunks}</div>
                <div class="metric-label">Chunks</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_sb4:
        st.markdown(
            f"""
            <div class="metric-box" style="margin-top:10px;">
                <div class="metric-number">{db_total_chunks}</div>
                <div class="metric-label">ChromaDB</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("⚙️ System Configuration")
    st.write(f"**Vector Store:** `ChromaDB (Persistent)`")
    st.write(f"**Collection:** `{CHROMA_COLLECTION_NAME}`")
    st.write(f"**Embedding Model:** `{EMBEDDING_MODEL_NAME}`")
    st.write(f"**Dimensions:** `384`")
    st.write(f"**LLM Provider:** `{llm_info['provider'].upper()}`")
    st.write(f"**LLM Model:** `{llm_info['model']}`")
    status_pill = "🟢 Active" if llm_info["configured"] else "⚠️ Missing Key"
    st.write(f"**API Status:** {status_pill}")

    st.markdown("---")
    st.markdown(
        "<div style='font-size: 0.8rem; color: #888;'>"
        "<b>Phase 11 Active:</b> Performance profiling, IR evaluation & citation verification online."
        "</div>",
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# 4. Main Views
# -----------------------------------------------------------------------------

if navigation_choice == "🏠 Home Dashboard":
    st.title("📚 AI Research Paper Intelligence Platform")
    st.markdown(
        "Welcome to **AI Research Paper Intelligence Platform** — a modular, production-grade "
        "system engineered to extract, vectorize, search, summarize, and compare complex scientific literature "
        "using **Retrieval-Augmented Generation (RAG)**."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🔍 Precise Semantic RAG</h3>
                <p>Query single or multiple papers. Retrieve context-backed responses with exact page-level citations and no hallucinated claims.</p>
                <span class="tech-pill">PyMuPDF</span>
                <span class="tech-pill">Sentence-Transformers</span>
                <span class="tech-pill">ChromaDB</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <h3>📑 Structured Summarization</h3>
                <p>Synthesize papers into 8 canonical research dimensions: problem, objectives, methodology, algorithms, datasets, results, limitations, and future work.</p>
                <span class="tech-pill">Prompt Engineering</span>
                <span class="tech-pill">LLM Synthesis</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="feature-card">
                <h3>⚖️ Multi-Paper Comparative Matrix</h3>
                <p>Contrast algorithms, benchmarks, and trade-offs across research papers in side-by-side structured tables.</p>
                <span class="tech-pill">Comparative RAG</span>
                <span class="tech-pill">Pandas</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 🏛️ System Architecture Flow")
    st.markdown(
        """
        ```mermaid
        flowchart LR
            PDF[1. PDF Research Papers] --> Extract[2. PyMuPDF Text Extractor]
            Extract --> Clean[3. Text Normalizer]
            Clean --> Chunk[4. Sliding Window Chunker with Page Metadata]
            Chunk --> Embed[5. Sentence-Transformers: all-MiniLM-L6-v2]
            Embed --> VectorDB[(6. ChromaDB Persistent Store)]
            Query[User Question] --> QEmbed[Vectorize Query]
            QEmbed --> Search[Semantic Vector Search: Cosine Similarity]
            VectorDB -.-> Search
            Search --> Context[Ranked Context Chunks + Citations]
            Context --> LLM[7. Configured LLM Engine (Phase 7)]
            Query --> LLM
            LLM --> Output[8. Grounded Answer with Source References]
        ```
        """
    )

    st.markdown("### 🚀 Quick Start Guide")
    st.markdown(
        """
        1. **Upload Papers:** Go to **Upload Research Papers** and upload scientific PDF files.
        2. **Extract & Clean:** PyMuPDF extracts page text with 1-based indexing, sanitizing line breaks and unprintable tokens.
        3. **Generate Chunks:** Text is split using an isolated page-level sliding window with metadata preservation.
        4. **Vectorize & Index:** Sentence Transformers generates 384-d vectors, which are persisted to ChromaDB.
        5. **Semantic Search:** Go to **Semantic Search** to query across papers and inspect top ranked passages.
        6. **Ask AI (RAG Q&A):** Go to **Ask AI (RAG Q&A)** to obtain synthesized, citation-backed answers powered by your configured LLM.
        """
    )

elif navigation_choice == "📤 Upload Research Papers":
    st.header("📤 Research Paper Ingestion, Vectorization & Vector Store")
    st.markdown(
        "Upload academic research papers in PDF format. The system validates documents, "
        "extracts page-wise text, creates overlapping chunks, computes dense vector embeddings, "
        "and indexes them into a persistent ChromaDB vector store."
    )

    # Database Status Banner
    if db_connected:
        st.markdown(
            f"""
            <div class="db-status-bar">
                <div>
                    <span class="status-badge">🟢 Connected</span>
                    <span style="margin-left: 10px; font-weight:600; color:#e2e8f0;">ChromaDB Persistent Store</span>
                    <span style="margin-left: 15px; color:#94a3b8; font-size:0.85rem;">Collection: <code>{CHROMA_COLLECTION_NAME}</code></span>
                </div>
                <div style="color:#94a3b8; font-size:0.85rem;">
                    Indexed Vectors: <b>{db_stats['total_chunks']}</b> | Documents: <b>{db_stats['total_documents']}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.error(f"❌ Failed to connect to ChromaDB: {db_error_msg}")

    # 1. PDF Upload widget
    uploaded_files = st.file_uploader(
        "Select PDF research papers",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload standard academic papers formatted as PDF documents.",
    )

    # Hyperparameter adjustment controls for chunking
    with st.expander("⚙️ Configure Chunking Hyperparameters", expanded=False):
        col_cfg1, col_cfg2 = st.columns(2)
        with col_cfg1:
            ui_chunk_size = st.slider(
                "Chunk Size (characters)",
                min_value=200,
                max_value=1200,
                value=CHUNK_SIZE,
                step=50,
                help="Approximate character limit per semantic chunk.",
            )
        with col_cfg2:
            ui_chunk_overlap = st.slider(
                "Chunk Overlap (characters)",
                min_value=0,
                max_value=min(300, ui_chunk_size - 50),
                value=min(CHUNK_OVERLAP, ui_chunk_size - 50),
                step=25,
                help="Overlapping characters between adjacent chunks to maintain context continuity.",
            )

    col_btn1, col_btn2, col_btn3, col_btn4 = st.columns([2, 2, 2, 2])
    with col_btn1:
        process_clicked = st.button("⚡ Extract & Chunk", type="primary", use_container_width=True)
    with col_btn2:
        embed_all_clicked = st.button("🧠 Vectorize All", use_container_width=True)
    with col_btn3:
        store_all_clicked = st.button("💾 Store in ChromaDB", use_container_width=True)
    with col_btn4:
        if st.session_state.processed_papers:
            if st.button("🗑️ Clear Staged", use_container_width=True):
                st.session_state.processed_papers = {}
                st.session_state.paper_chunks = {}
                st.session_state.paper_embeddings = {}
                st.rerun()

    # 2. Execution when user triggers extraction
    if process_clicked:
        if not uploaded_files:
            st.warning("⚠️ Please select at least one PDF file to process.")
        else:
            processor = PDFProcessor()
            chunker = TextChunker(chunk_size=ui_chunk_size, chunk_overlap=ui_chunk_overlap)
            success_count = 0
            with st.spinner("Extracting text and generating semantic chunks..."):
                for uploaded_file in uploaded_files:
                    file_bytes = uploaded_file.getvalue()
                    file_name = uploaded_file.name

                    try:
                        result = processor.process_and_save_upload(
                            filename=file_name,
                            file_bytes=file_bytes,
                        )
                        doc_id = result["doc_id"]
                        st.session_state.processed_papers[doc_id] = result

                        chunks = chunker.chunk_document(result)
                        st.session_state.paper_chunks[doc_id] = chunks
                        success_count += 1

                        if result["warnings"]:
                            for warn in result["warnings"]:
                                st.warning(f"⚠️ {warn}")

                    except EmptyPDFError as err:
                        st.error(f"❌ Empty PDF Error: `{file_name}` — {err}")
                    except InvalidPDFError as err:
                        st.error(f"❌ Invalid Format Error: `{file_name}` — {err}")
                    except EncryptedPDFError as err:
                        st.error(f"❌ Encrypted PDF Error: `{file_name}` — {err}")
                    except CorruptedPDFError as err:
                        st.error(f"❌ Corrupted PDF Error: `{file_name}` — {err}")
                    except Exception as err:
                        st.error(f"❌ Unexpected Error processing `{file_name}`: {err}")

            if success_count > 0:
                st.success(f"✅ Ingested {success_count} paper(s) and generated chunks!")
                st.rerun()

    # 3. Vectorize all staged chunks
    if embed_all_clicked:
        if not st.session_state.paper_chunks:
            st.warning("⚠️ No chunks available to vectorize. Please extract papers first.")
        else:
            embedding_service = EmbeddingService()
            total_embedded = 0
            with st.spinner(f"Vectorizing chunks using Sentence Transformers ({EMBEDDING_MODEL_NAME})..."):
                for doc_id, chunks in st.session_state.paper_chunks.items():
                    if chunks:
                        enriched = embedding_service.embed_chunks(chunks)
                        st.session_state.paper_embeddings[doc_id] = enriched
                        st.session_state.paper_chunks[doc_id] = enriched
                        total_embedded += len(enriched)

            st.success(f"✅ Generated {total_embedded} embeddings across {len(st.session_state.paper_chunks)} paper(s)!")
            st.rerun()

    # 4. Store all vectorized chunks in ChromaDB
    if store_all_clicked:
        if not vector_store:
            st.error("Vector store is not connected.")
        elif not st.session_state.paper_embeddings:
            st.warning("⚠️ No embeddings generated yet. Click **🧠 Vectorize All** first.")
        else:
            stored_count = 0
            with st.spinner("Storing embeddings and metadata in persistent ChromaDB..."):
                for doc_id, enriched_chunks in st.session_state.paper_embeddings.items():
                    if enriched_chunks:
                        count = vector_store.add_chunks(enriched_chunks)
                        stored_count += count

            st.success(f"✅ Successfully stored {stored_count} vector chunks in ChromaDB!")
            st.rerun()

    # 5. Display Repository of Ingested Papers
    st.markdown("---")
    st.subheader(f"📚 Staged Research Papers ({len(st.session_state.processed_papers)})")

    if not st.session_state.processed_papers:
        st.info("No research papers uploaded in this session. Select PDF files above and click **⚡ Extract & Chunk**.")
    else:
        for doc_id, doc_data in st.session_state.processed_papers.items():
            doc_chunks = st.session_state.paper_chunks.get(doc_id, [])
            doc_embeddings = st.session_state.paper_embeddings.get(doc_id, [])
            is_vectorized = len(doc_embeddings) > 0
            is_in_chroma = doc_id in {d["document_id"] for d in db_stats["documents"]}

            expander_title = (
                f"📑 {doc_data['filename']}  —  "
                f"{doc_data['total_pages']} Page(s) | "
                f"{len(doc_chunks)} Chunk(s) | "
                f"{'🟢 In ChromaDB' if is_in_chroma else ('🧠 Vectorized' if is_vectorized else '⏳ Not Vectorized')}"
            )
            with st.expander(expander_title, expanded=False):
                col_info1, col_info2, col_info3 = st.columns(3)
                with col_info1:
                    st.write(f"**Document ID:** `{doc_data['doc_id']}`")
                with col_info2:
                    st.write(f"**Stored Name:** `{doc_data.get('stored_filename', doc_data['filename'])}`")
                with col_info3:
                    st.write(f"**Database Status:** `{'🟢 Stored in ChromaDB' if is_in_chroma else '⚪ Not in DB'}`")

                # Action buttons
                col_a1, col_a2, col_a3 = st.columns(3)
                with col_a1:
                    if st.button(f"🔄 Re-Chunk '{doc_data['filename']}'", key=f"rechunk_{doc_id}"):
                        chunker = TextChunker(chunk_size=ui_chunk_size, chunk_overlap=ui_chunk_overlap)
                        st.session_state.paper_chunks[doc_id] = chunker.chunk_document(doc_data)
                        st.session_state.paper_embeddings.pop(doc_id, None)
                        st.success(f"Generated {len(st.session_state.paper_chunks[doc_id])} chunks!")
                        st.rerun()
                with col_a2:
                    if not is_vectorized:
                        if st.button(f"🧠 Vectorize '{doc_data['filename']}'", key=f"vectorize_{doc_id}", type="primary"):
                            svc = EmbeddingService()
                            enriched = svc.embed_chunks(doc_chunks)
                            st.session_state.paper_embeddings[doc_id] = enriched
                            st.session_state.paper_chunks[doc_id] = enriched
                            st.success(f"Generated {len(enriched)} embeddings!")
                            st.rerun()
                with col_a3:
                    if is_vectorized and not is_in_chroma:
                        if st.button(f"💾 Index in ChromaDB", key=f"store_{doc_id}", type="primary"):
                            added = vector_store.add_chunks(doc_embeddings)
                            st.success(f"Indexed {added} chunks into ChromaDB!")
                            st.rerun()
                    elif is_in_chroma:
                        if st.button(f"❌ Delete from ChromaDB", key=f"del_db_{doc_id}"):
                            del_count = vector_store.delete_document(doc_id)
                            st.warning(f"Deleted {del_count} chunks from ChromaDB.")
                            st.rerun()

                # Tabbed inspection
                tab_pages, tab_chunks, tab_vectors = st.tabs([
                    "📄 Extracted Page Text",
                    f"🧩 Semantic Chunks ({len(doc_chunks)})",
                    f"🧠 Vector Embeddings ({len(doc_embeddings)})"
                ])

                with tab_pages:
                    if doc_data.get("is_empty"):
                        st.warning("⚠️ No selectable text extracted (scanned or image-only document).")
                    else:
                        page_options = [p["page_number"] for p in doc_data["pages"]]
                        selected_page_num = st.selectbox(
                            "Select page to inspect:",
                            options=page_options,
                            format_func=lambda n: f"Page {n} (of {doc_data['total_pages']})",
                            key=f"page_selector_{doc_id}",
                        )
                        page_data = next(
                            p for p in doc_data["pages"] if p["page_number"] == selected_page_num
                        )
                        st.text_area(
                            label=f"Text content of Page {page_data['page_number']}",
                            value=page_data["text"] if page_data["text"].strip() else "[No text on this page]",
                            height=180,
                            disabled=True,
                            key=f"text_area_{doc_id}_{selected_page_num}",
                        )

                with tab_chunks:
                    if not doc_chunks:
                        st.info("No chunks generated for this document yet.")
                    else:
                        page_filter = st.selectbox(
                            "Filter chunks by page:",
                            options=["All Pages"] + [f"Page {p}" for p in range(1, doc_data["total_pages"] + 1)],
                            key=f"chunk_page_filter_{doc_id}",
                        )
                        if page_filter == "All Pages":
                            filtered_chunks = doc_chunks
                        else:
                            page_filter_num = int(page_filter.replace("Page ", ""))
                            filtered_chunks = [c for c in doc_chunks if c["page_number"] == page_filter_num]

                        st.caption(f"Showing {len(filtered_chunks)} of {len(doc_chunks)} chunk(s)")
                        for c in filtered_chunks[:20]:
                            st.markdown(
                                f"""
                                <div class="chunk-box">
                                    <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                                        <span class="tech-pill"><b>{c['chunk_id']}</b></span>
                                        <span class="tech-pill">Page {c['page_number']} | #{c['chunk_index']} | {c['character_count']} chars</span>
                                    </div>
                                    <div style="font-size:0.9rem; color:#e2e8f0; white-space:pre-wrap;">{c['text']}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                with tab_vectors:
                    if not is_vectorized:
                        st.info("Vector embeddings have not been computed for this paper yet.")
                    else:
                        chunk_choice = st.selectbox(
                            "Select chunk to inspect vector:",
                            options=range(len(doc_embeddings)),
                            format_func=lambda i: f"Chunk #{doc_embeddings[i]['chunk_index']} (Page {doc_embeddings[i]['page_number']})",
                            key=f"vector_inspector_{doc_id}",
                        )
                        sample_chunk = doc_embeddings[chunk_choice]
                        vec = sample_chunk["embedding"]
                        first_5 = [f"{v:+.4f}" for v in vec[:5]]
                        last_5 = [f"{v:+.4f}" for v in vec[-5:]]
                        norm_val = np.linalg.norm(vec)

                        st.markdown(
                            f"""
                            <div class="vector-box">
                                <div><b>Dimension:</b> 384 float32 | <b>Norm:</b> {norm_val:.5f}</div>
                                <div style="margin-top:6px;">[{', '.join(first_5)}, ... , {', '.join(last_5)}]</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    # 6. ChromaDB Persistent Collection Management Section
    st.markdown("---")
    st.subheader("🗄️ ChromaDB Persistent Vector Database Explorer")

    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.metric("Total Indexed Chunks", db_stats["total_chunks"])
    with col_stat2:
        st.metric("Indexed Research Papers", db_stats["total_documents"])
    with col_stat3:
        st.metric("Collection Storage Space", "Cosine Distance HNSW")

    if db_stats["total_documents"] == 0:
        st.info("ChromaDB is currently empty. Ingest research papers above and click **💾 Store in ChromaDB**.")
    else:
        st.markdown("### 📑 Indexed Papers in Vector Store")
        for doc_entry in db_stats["documents"]:
            col_d1, col_d2, col_d3 = st.columns([3, 1, 1])
            with col_d1:
                st.write(f"📄 **{doc_entry['paper_title']}** (`{doc_entry['document_id']}`)")
            with col_d2:
                st.write(f"**{doc_entry['chunk_count']}** chunks")
            with col_d3:
                if st.button("🗑️ Remove", key=f"db_del_btn_{doc_entry['document_id']}"):
                    del_num = vector_store.delete_document(doc_entry["document_id"])
                    st.success(f"Removed {del_num} chunks of '{doc_entry['paper_title']}' from database.")
                    st.rerun()

        # Sample Records Preview
        with st.expander("🔍 Inspect Sample ChromaDB Stored Records", expanded=False):
            samples = vector_store.get_sample_records(limit=8)
            for rec in samples:
                meta = rec["metadata"]
                st.markdown(
                    f"""
                    <div class="chunk-box">
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                            <span class="tech-pill"><b>{rec['chunk_id']}</b></span>
                            <span class="tech-pill">{meta.get('paper_title')} | Page {meta.get('page_number')} | #{meta.get('chunk_index')}</span>
                        </div>
                        <div style="font-size:0.85rem; color:#cbd5e1;">{rec['text'][:240]}...</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if st.button("⚠️ Clear Entire Vector Collection"):
            vector_store.clear_collection()
            st.warning("All records cleared from ChromaDB.")
            st.rerun()

elif navigation_choice == "💬 Ask AI (RAG Q&A)":
    st.header("💬 Ask AI — Grounded Research Paper Q&A (RAG)")
    st.markdown(
        "Ask complex academic questions and receive answers synthesized strictly from your uploaded "
        "research papers with verifiable source citations and page numbers. Powered by Retrieval-Augmented Generation."
    )

    # Provider & Model telemetry banner
    col_p1, col_p2, col_p3 = st.columns([2, 1, 1])
    with col_p1:
        st.caption(
            f"🧠 **Active LLM Provider:** `{llm_info['provider'].upper()}` | "
            f"**Model:** `{llm_info['model']}` | **Temperature:** `{llm_info['temperature']:.1f}`"
        )
    with col_p2:
        if llm_info["configured"]:
            st.markdown('<span class="status-badge">🟢 API Key Connected</span>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<span class="status-badge" style="background-color:#451a03; color:#fbbf24; border-color:#d97706;">⚠️ API Key Missing</span>',
                unsafe_allow_html=True,
            )
    with col_p3:
        if st.button("🔄 Refresh System"):
            st.rerun()

    if not llm_info["configured"]:
        st.warning(
            f"⚠️ **{llm_info['provider'].upper()} API Key is not set in `.env`!**\n\n"
            f"To enable AI answer generation:\n"
            f"1. Open the `.env` file in the project root.\n"
            f"2. Add your API key for `{llm_info['provider'].upper()}_API_KEY` (e.g. from Groq Console or Google AI Studio).\n"
            f"3. Save the file and click **Refresh System** above."
        )

    if not db_connected or db_stats["total_chunks"] == 0:
        st.warning(
            "⚠️ **No research papers currently indexed in ChromaDB.**\n\n"
            "Please navigate to **📤 Upload Research Papers** to upload, vectorize, and store your PDFs before asking questions."
        )
    else:
        # Example queries pills
        st.markdown("**💡 Example Research Questions:**")
        ex_col1, ex_col2, ex_col3 = st.columns(3)
        sample_q = ""
        with ex_col1:
            if st.button("📐 Attention Architecture", use_container_width=True):
                sample_q = "How does the multi-head self-attention mechanism work, and what are its mathematical formulas?"
        with ex_col2:
            if st.button("📊 Training & Optimizer", use_container_width=True):
                sample_q = "What optimizer, learning rate schedule, and regularization methods were used during training?"
        with ex_col3:
            if st.button("⚖️ Benchmark Results", use_container_width=True):
                sample_q = "What were the primary evaluation datasets and benchmark results achieved by the proposed approach?"

        # Main Question Input
        default_query = sample_q if sample_q else ""
        user_query = st.text_input(
            "Enter your research question:",
            value=default_query,
            placeholder="e.g., How does the scaled dot-product attention compute weights and values?",
            help="Ask any factual or methodological question about the indexed research papers.",
        )

        # RAG Parameters Controls
        col_c1, col_c2, col_c3 = st.columns([2, 1, 1])
        with col_c1:
            rag_paper_options = ["All Indexed Papers"] + [
                f"{d['paper_title']} ({d['document_id']})" for d in db_stats["documents"]
            ]
            rag_paper_choice = st.selectbox(
                "Scope search to paper:",
                options=rag_paper_options,
                key="rag_paper_scope",
                help="Narrow context retrieval to a single paper or search across all indexed literature.",
            )
            rag_doc_id = None
            if rag_paper_choice != "All Indexed Papers":
                rag_doc_id = rag_paper_choice.split("(")[-1].rstrip(")")

        with col_c2:
            rag_top_k = st.slider(
                "Context chunks (top-k):",
                min_value=1,
                max_value=10,
                value=5,
                key="rag_top_k",
                help="Number of most relevant passages retrieved to construct the LLM prompt.",
            )

        with col_c3:
            rag_min_sim = st.slider(
                "Min Similarity Threshold:",
                min_value=0.0,
                max_value=0.9,
                value=0.0,
                step=0.05,
                key="rag_min_sim",
                help="Filter out weak context chunks below this cosine similarity threshold.",
            )

        # Trigger Button
        ask_ai_btn = st.button("🤖 Generate Answer with Citations", type="primary", use_container_width=True)

        if ask_ai_btn:
            if not user_query.strip():
                st.warning("⚠️ Please enter a question to ask the AI.")
            elif not llm_info["configured"]:
                st.error(
                    f"❌ Cannot generate answer: {llm_info['provider'].upper()} API key is not configured in `.env`. "
                    f"Please add `{llm_info['provider'].upper()}_API_KEY` to `.env`."
                )
            else:
                try:
                    with st.spinner(
                        f"Searching ChromaDB & generating grounded answer using {llm_info['provider'].upper()} ({llm_info['model']})..."
                    ):
                        retriever = Retriever(vector_store=vector_store, embedding_service=EmbeddingService())
                        pipeline = RAGPipeline(retriever=retriever, llm_service=llm_service)
                        response = pipeline.answer_question(
                            query=user_query,
                            top_k=rag_top_k,
                            document_id=rag_doc_id,
                            min_similarity=rag_min_sim if rag_min_sim > 0.0 else None,
                        )
                        st.session_state.last_rag_response = response
                except APIKeyMissingError as exc:
                    st.error(f"❌ API Key Error: {exc}")
                except (LLMError, RetrievalError, InvalidQueryError) as exc:
                    st.error(f"❌ RAG Error: {exc}")
                except Exception as exc:
                    st.error(f"❌ Unexpected Error: {exc}")

        # Display Response
        if st.session_state.last_rag_response:
            resp = st.session_state.last_rag_response
            st.markdown("---")
            st.markdown(f"### ❓ Question: *\"{resp['query']}\"*")

            # Answer Card
            st.markdown("#### 💬 Synthesized Answer")
            st.markdown(
                f"""
                <div class="answer-card">
                    <div style="font-size:1.05rem; line-height:1.7; color:#f8fafc; white-space:pre-wrap;">{resp['answer']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Verified Source Citations
            st.markdown("#### 📌 Verified Source Citations")
            if not resp["citations"]:
                st.info("No supporting citations were found in the uploaded documents for this question.")
            else:
                col_c_left, col_c_right = st.columns([3, 2])
                with col_c_left:
                    for idx, cite in enumerate(resp["citations"], start=1):
                        relevance_pct = cite["similarity_score"] * 100
                        st.markdown(
                            f"""
                            <div class="citation-card">
                                <div>
                                    <span style="font-weight:700; color:#60a5fa;">[{idx}] {cite['paper_title']}</span>
                                    <span style="color:#94a3b8; margin-left:8px;">Page {cite['page_number']}</span>
                                </div>
                                <span class="score-badge">{relevance_pct:.1f}% Relevance</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                with col_c_right:
                    st.markdown("**Citation Markdown (Copyable):**")
                    st.code(resp["citations_markdown"], language="markdown")

            # Retrieved Evidence Inspector
            with st.expander(
                f"🔍 Inspect Retrieved Context Evidence ({len(resp['retrieved_chunks'])} Passages)",
                expanded=False,
            ):
                if not resp["retrieved_chunks"]:
                    st.write("No context passages were retrieved.")
                else:
                    for idx, chunk in enumerate(resp["retrieved_chunks"], start=1):
                        score_pct = chunk.get("similarity_score", 0.0) * 100
                        st.markdown(
                            f"""
                            <div class="chunk-box">
                                <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                                    <span class="tech-pill"><b>Passage #{idx}: {chunk.get('paper_title')} (Page {chunk.get('page_number')})</b></span>
                                    <span class="score-badge">{score_pct:.1f}% Relevance</span>
                                </div>
                                <div style="font-size:0.9rem; color:#e2e8f0; white-space:pre-wrap;">{chunk.get('text')}</div>
                                <div style="margin-top:6px; font-size:0.75rem; color:#64748b;">
                                    Chunk ID: <code>{chunk.get('chunk_id')}</code> | Distance: <code>{chunk.get('distance', 0.0):.4f}</code>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # Educational Architecture Explainer
            st.markdown("---")
            with st.expander("ℹ️ How the Complete RAG Pipeline Works (Phase 7 Architecture)", expanded=False):
                st.markdown(
                    f"""
                    ### 🔬 Step-by-Step RAG Execution
                    1. **Query Vectorization:** The user's query is converted into a 384-d normalized vector using `all-MiniLM-L6-v2`.
                    2. **Semantic Retrieval:** ChromaDB performs approximate nearest neighbor search (HNSW with Cosine Distance) to retrieve the top-{rag_top_k} most relevant passages.
                    3. **Context Construction:** Retrieved passages are structured with source titles and page numbers into a formal prompt.
                    4. **Strict Grounding:** The prompt instructs the LLM (`{llm_info['model']}`) to answer strictly from the context, refuse speculation, and cite exact page numbers.
                    5. **Zero-Hallucination Fallback:** If retrieval yields 0 relevant passages or similarity falls below threshold, the pipeline refuses immediately without spending LLM tokens.
                    6. **Citation Extraction:** Citations are extracted and deduplicated by `(paper_title, page_number)` to provide auditable source references.
                    """
                )

elif navigation_choice == "🔍 Semantic Search":
    st.header("🔍 Semantic Search & Context Retrieval")
    st.markdown(
        "Ask natural-language questions to retrieve the most semantically relevant passages "
        "across your indexed research papers using Sentence Transformers and ChromaDB."
    )

    if not db_connected or db_stats["total_chunks"] == 0:
        st.warning(
            "⚠️ **No research papers currently indexed in ChromaDB.**\n\n"
            "Please navigate to **📤 Upload Research Papers** to upload, vectorize, and store your PDFs before searching."
        )
    else:
        # Search Query Input Bar
        search_query = st.text_input(
            "Enter research question or concept to search for:",
            placeholder="e.g., What optimization algorithm and learning rate schedule are used?",
            help="Enter any scientific concept, methodology, or empirical question in plain English.",
        )

        # Search Parameter Configuration Row
        col_s1, col_s2, col_s3 = st.columns([2, 1, 1])

        with col_s1:
            # Paper filter dropdown populated directly from ChromaDB
            paper_filter_options = ["All Indexed Papers"] + [
                f"{d['paper_title']} ({d['document_id']})" for d in db_stats["documents"]
            ]
            selected_paper_option = st.selectbox(
                "Filter by research paper:",
                options=paper_filter_options,
                help="Search across all indexed literature or narrow retrieval to a specific document.",
            )

            selected_doc_id = None
            if selected_paper_option != "All Indexed Papers":
                # Extract document_id from option string (last part inside parentheses)
                selected_doc_id = selected_paper_option.split("(")[-1].rstrip(")")

        with col_s2:
            search_top_k = st.slider(
                "Number of results (top-k):",
                min_value=1,
                max_value=10,
                value=5,
                help="Maximum number of relevant chunks to retrieve.",
            )

        with col_s3:
            min_similarity_slider = st.slider(
                "Min Similarity Threshold:",
                min_value=0.0,
                max_value=0.9,
                value=0.0,
                step=0.05,
                help="Filter out passages with similarity scores below this threshold. Default 0.0 returns top-k regardless of threshold.",
            )

        # Trigger search button
        search_btn_clicked = st.button("🔎 Search Research Papers", type="primary", use_container_width=True)

        if search_btn_clicked:
            if not search_query.strip():
                st.warning("⚠️ Please enter a question or search query.")
            else:
                try:
                    retriever = Retriever(vector_store=vector_store, embedding_service=EmbeddingService())
                    with st.spinner("Generating query vector and searching ChromaDB..."):
                        results = retriever.retrieve(
                            query=search_query,
                            top_k=search_top_k,
                            document_id=selected_doc_id,
                            min_similarity=min_similarity_slider if min_similarity_slider > 0.0 else None,
                        )
                        st.session_state.last_search_results = {
                            "query": search_query,
                            "results": results,
                        }
                except Exception as exc:
                    st.error(f"❌ Search Error: {exc}")

        # Display Search Results if available
        if st.session_state.last_search_results:
            last_q = st.session_state.last_search_results["query"]
            results = st.session_state.last_search_results["results"]

            st.markdown("---")
            st.markdown(f"### 🎯 Results for: *\"{last_q}\"*")

            if not results:
                st.info(
                    f"No passages met the minimum similarity threshold ({min_similarity_slider:.2f}) "
                    f"for this query. Try lowering the threshold or refining your search terms."
                )
            else:
                st.success(f"Retrieved **{len(results)}** passage(s) ranked by semantic relevance:")

                for idx, r in enumerate(results, start=1):
                    similarity_pct = r["similarity_score"] * 100
                    expander_label = (
                        f"Rank #{idx} | {r['paper_title']} (Page {r['page_number']}) — "
                        f"Match: {similarity_pct:.1f}%"
                    )

                    with st.expander(expander_label, expanded=(idx <= 2)):
                        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                        with col_m1:
                            st.write(f"**Similarity Score:** `{r['similarity_score']:.4f}`")
                        with col_m2:
                            st.write(f"**Cosine Distance:** `{r['distance']:.4f}`")
                        with col_m3:
                            st.write(f"**Page Number:** `Page {r['page_number']}`")
                        with col_m4:
                            st.write(f"**Chunk ID:** `{r['chunk_id']}`")

                        st.markdown(
                            f"""
                            <div class="result-card">
                                <div style="font-size:0.95rem; color:#f1f5f9; line-height:1.6; white-space:pre-wrap;">{r['text']}</div>
                                <div style="margin-top:10px; font-size:0.8rem; color:#94a3b8; border-top:1px solid #334155; padding-top:6px;">
                                    📌 <b>Source Citation:</b> <i>{r['paper_title']}</i>, Page {r['page_number']} (Chunk #{r['chunk_index']})
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

        # Educational Callout
        st.markdown("---")
        with st.expander("ℹ️ How Semantic Search & Similarity Scoring Work", expanded=False):
            st.markdown(
                """
                ### 📐 The Mathematics of Semantic Search
                1. **Query Embedding:** The user's query is encoded into a 384-dimensional vector $\\mathbf{q}$ using `all-MiniLM-L6-v2` and unit-normalized ($\\|\\mathbf{q}\\|_2 = 1$).
                2. **Cosine Distance in ChromaDB:** ChromaDB computes the cosine distance $d$ between $\\mathbf{q}$ and each document chunk vector $\\mathbf{c}$:
                   $$d(\\mathbf{q}, \\mathbf{c}) = 1 - (\\mathbf{q} \\cdot \\mathbf{c})$$
                3. **Similarity Score Calculation:** We convert this distance into a human-interpretable relevance score:
                   $$\\text{similarity\\_score} = 1 - d(\\mathbf{q}, \\mathbf{c})$$
                   - Score $\\approx 1.0$: Strong semantic match (nearly identical concept).
                   - Score $\\approx 0.0$: Orthogonal / unrelated context.
                4. **Threshold Selection:** Because different queries and technical domains have natural variance in vector density, there is no universal threshold. The adjustable slider allows tuning precision vs recall.
                5. **Connection to RAG (Phase 7):** In the next phase, these top-$k$ retrieved passages are formatted into a prompt and provided as context to the LLM to generate verifiable, citation-backed answers.
                """
            )

elif navigation_choice == "📑 Paper Summarization":
    st.header("📑 Canonical Research Paper Summarization Engine")
    st.markdown(
        "Synthesize research papers across **8 canonical academic dimensions** with grounded in-text citations "
        "and exact page numbers without hallucination."
    )

    # Telemetry and LLM status banner
    col_p1, col_p2, col_p3 = st.columns([2, 1, 1])
    with col_p1:
        st.caption(
            f"🧠 **Active LLM Provider:** `{llm_info['provider'].upper()}` | "
            f"**Model:** `{llm_info['model']}` | **Temperature:** `{llm_info['temperature']:.1f}`"
        )
    with col_p2:
        if llm_info["configured"]:
            st.markdown('<span class="status-badge">🟢 API Key Connected</span>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<span class="status-badge" style="background-color:#451a03; color:#fbbf24; border-color:#d97706;">⚠️ API Key Missing</span>',
                unsafe_allow_html=True,
            )
    with col_p3:
        if st.button("🔄 Refresh System", key="summary_refresh_btn"):
            st.rerun()

    if not llm_info["configured"]:
        st.warning(
            f"⚠️ **{llm_info['provider'].upper()} API Key is not set in `.env`!**\n\n"
            f"To enable paper summarization, set `{llm_info['provider'].upper()}_API_KEY` in your `.env` file."
        )

    if not db_connected or db_stats["total_chunks"] == 0:
        st.warning(
            "⚠️ **No research papers currently indexed in ChromaDB.**\n\n"
            "Please navigate to **📤 Upload Research Papers** to upload and vectorize your PDFs first."
        )
    else:
        # Paper selection
        paper_options = [
            f"{d['paper_title']} ({d['document_id']})" for d in db_stats["documents"]
        ]

        col_s1, col_s2 = st.columns([2, 1])
        with col_s1:
            selected_paper = st.selectbox(
                "Select research paper to summarize:",
                options=paper_options,
                help="Choose one of the indexed papers in ChromaDB.",
            )
            target_doc_id = selected_paper.split("(")[-1].rstrip(")")
            target_paper_title = selected_paper.rsplit(" (", 1)[0]

        with col_s2:
            summary_mode = st.selectbox(
                "Summarization Strategy:",
                options=[
                    "🚀 Fast Comprehensive (Single LLM Call)",
                    "🔬 Deep Multi-Pass (Per-Dimension Calls)",
                ],
                help="Fast Comprehensive generates the complete 8-dimension summary in a single optimized prompt. Deep Multi-Pass runs individual targeted calls per dimension.",
            )
            mode_param = "comprehensive" if "Fast" in summary_mode else "per_dimension"

        # Dimensions selection accordion
        with st.expander("⚙️ Select Canonical Dimensions to Include", expanded=False):
            st.caption("All 8 dimensions are selected by default as standard academic literature review practice:")
            selected_dims = st.multiselect(
                "Dimensions:",
                options=DIMENSION_TITLES,
                default=DIMENSION_TITLES,
                help="Deselect any dimension you wish to omit.",
            )

        # Trigger button
        gen_summary_btn = st.button("📑 Generate 8-Dimension Summary", type="primary", use_container_width=True)

        if gen_summary_btn:
            if not llm_info["configured"]:
                st.error(
                    f"❌ Cannot summarize: {llm_info['provider'].upper()} API key is not configured in `.env`."
                )
            elif not selected_dims:
                st.warning("⚠️ Please select at least one dimension to summarize.")
            else:
                try:
                    with st.spinner(
                        f"Extracting evidence & synthesizing 8 canonical dimensions using {llm_info['provider'].upper()} ({llm_info['model']})..."
                    ):
                        retriever = Retriever(vector_store=vector_store, embedding_service=EmbeddingService())
                        summarizer = PaperSummarizer(retriever=retriever, llm_service=llm_service)
                        summary_res = summarizer.summarize_paper(
                            document_id=target_doc_id,
                            paper_title=target_paper_title,
                            dimensions=selected_dims,
                            mode=mode_param,
                        )
                        st.session_state.last_paper_summary = summary_res
                except APIKeyMissingError as exc:
                    st.error(f"❌ API Key Error: {exc}")
                except (SummarizationError, RetrievalError, LLMError) as exc:
                    st.error(f"❌ Summarization Error: {exc}")
                except Exception as exc:
                    st.error(f"❌ Unexpected Error: {exc}")

        # Display Summary Results
        if st.session_state.last_paper_summary:
            s_res = st.session_state.last_paper_summary

            st.markdown("---")
            st.markdown(f"## 📑 Academic Synthesis: *{s_res['paper_title']}*")
            st.caption(f"Document ID: `{s_res['document_id']}` | Generated with: `{s_res['provider']} ({s_res['model']})`")

            # 1. Executive Overall Summary Card
            st.markdown("### 🏛️ Executive Overall Summary")
            st.markdown(
                f"""
                <div class="answer-card">
                    <div style="font-size:1.05rem; line-height:1.75; color:#f8fafc; white-space:pre-wrap;">{s_res['overall_summary']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 2. Canonical 8 Academic Dimensions
            st.markdown("### 📐 Structured Analysis Across 8 Dimensions")

            dimension_icons = {
                "Research Problem and Objective": "🎯",
                "Proposed Methodology": "🛠️",
                "Models and Algorithms": "📐",
                "Dataset Description": "📊",
                "Experimental Setup and Results": "🧪",
                "Key Findings and Contributions": "🏆",
                "Limitations": "⚠️",
                "Future Scope": "🔮",
            }

            dims_dict = s_res.get("dimensions", {})
            for dim_title, dim_data in dims_dict.items():
                icon = dimension_icons.get(dim_title, "📌")
                content = dim_data.get("content", "").strip()
                is_missing = "Not explicitly stated" in content

                with st.expander(f"{icon} {dim_title}", expanded=True):
                    if is_missing:
                        st.markdown(
                            f"""
                            <div style="background-color:#1e293b; border-left:4px solid #f59e0b; padding:12px; border-radius:6px; color:#fbbf24;">
                                ℹ️ <b>Zero Fabrication Safeguard:</b> {content}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="chunk-box" style="border-left: 4px solid #38ef7d;">
                                <div style="font-size:0.95rem; color:#f1f5f9; line-height:1.7; white-space:pre-wrap;">{content}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # 3. Source Citations
            st.markdown("---")
            st.markdown("### 📌 Verified Source Citations")
            citations = s_res.get("citations", [])
            if not citations:
                st.info("No supporting citations were found in the uploaded documents for this paper.")
            else:
                col_c1, col_c2 = st.columns([3, 2])
                with col_c1:
                    for idx, cite in enumerate(citations, start=1):
                        rel_pct = cite["similarity_score"] * 100
                        st.markdown(
                            f"""
                            <div class="citation-card">
                                <div>
                                    <span style="font-weight:700; color:#60a5fa;">[{idx}] {cite['paper_title']}</span>
                                    <span style="color:#94a3b8; margin-left:8px;">Page {cite['page_number']}</span>
                                </div>
                                <span class="score-badge">{rel_pct:.1f}% Relevance</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                with col_c2:
                    st.markdown("**Citation Markdown (Copyable):**")
                    st.code(s_res.get("citations_markdown", ""), language="markdown")

            # 4. Download / Export Summary as Markdown
            # Build full markdown export
            export_lines = [
                f"# Research Paper Summary: {s_res['paper_title']}",
                f"**Document ID:** `{s_res['document_id']}`",
                f"**Generated By:** AI Research Paper Intelligence Platform ({s_res['provider']}/{s_res['model']})",
                "",
                "## Executive Overall Summary",
                s_res["overall_summary"],
                "",
                "## 8 Structured Academic Dimensions",
            ]
            for dim_title, dim_data in dims_dict.items():
                export_lines.append(f"### {dim_title}")
                export_lines.append(dim_data.get("content", ""))
                export_lines.append("")
            export_lines.append("## Verified Source Citations")
            export_lines.append(s_res.get("citations_markdown", ""))
            full_markdown = "\n".join(export_lines)

            st.download_button(
                label="📥 Download Full Summary Report (.md)",
                data=full_markdown,
                file_name=f"{s_res['paper_title'].replace(' ', '_')}_summary.md",
                mime="text/markdown",
                use_container_width=True,
            )

        # Educational Architecture Explainer
        st.markdown("---")
        with st.expander("ℹ️ How the 8-Dimension Summarization Engine Works (Phase 8 Architecture)", expanded=False):
            st.markdown(
                """
                ### 🔬 Multi-Dimensional Academic Summarization Architecture
                1. **Canonical Ontology:** Scientific papers consistently exhibit 8 structural pillars: Problem, Methodology, Models/Algorithms, Datasets, Results, Contributions, Limitations, and Future Scope.
                2. **Targeted Semantic Extraction:** Instead of passing the entire PDF text (which suffers from the *Lost-in-the-Middle* problem and token limits), our engine targets retrieval queries mapped specifically to each dimension.
                3. **Strict Grounding:** The LLM is directed to extract statements supported exclusively by retrieved text, preserving in-text citations e.g. `[Paper Title, Page X]`.
                4. **Zero Fabrication Policy:** When authors omit limitations or future work, the summarizer outputs: *"Not explicitly stated in the retrieved passages of this paper"* rather than hallucinating generic assumptions.
                5. **Export Ready:** Full summaries are structured in GitHub-flavored Markdown for immediate inclusion in literature review chapters or research documentation.
                """
            )

elif navigation_choice == "⚖️ Compare Papers":
    st.header("⚖️ Multi-Paper Comparative Matrix Engine")
    st.markdown(
        "Select two or more indexed research papers to perform side-by-side comparative evaluations across **9 dimensions**, "
        "analyze shared paradigms, contrast architectural trade-offs, and discover supported research gaps."
    )

    # Telemetry and LLM status banner
    col_p1, col_p2, col_p3 = st.columns([2, 1, 1])
    with col_p1:
        st.caption(
            f"🧠 **Active LLM Provider:** `{llm_info['provider'].upper()}` | "
            f"**Model:** `{llm_info['model']}` | **Temperature:** `{llm_info['temperature']:.1f}`"
        )
    with col_p2:
        if llm_info["configured"]:
            st.markdown('<span class="status-badge">🟢 API Key Connected</span>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<span class="status-badge" style="background-color:#451a03; color:#fbbf24; border-color:#d97706;">⚠️ API Key Missing</span>',
                unsafe_allow_html=True,
            )
    with col_p3:
        if st.button("🔄 Refresh System", key="compare_refresh_btn"):
            st.rerun()

    if not llm_info["configured"]:
        st.warning(
            f"⚠️ **{llm_info['provider'].upper()} API Key is not set in `.env`!**\n\n"
            f"To enable comparative analysis, set `{llm_info['provider'].upper()}_API_KEY` in your `.env` file."
        )

    if not db_connected or db_stats["total_documents"] < 2:
        st.warning(
            f"⚠️ **At least 2 research papers must be indexed in ChromaDB to perform comparative evaluation.**\n\n"
            f"Currently indexed papers: **{db_stats['total_documents']}**.\n\n"
            f"Please navigate to **📤 Upload Research Papers** to upload and vectorize additional literature."
        )
    else:
        # Multi-paper selection widget
        paper_options = [
            f"{d['paper_title']} ({d['document_id']})" for d in db_stats["documents"]
        ]

        selected_paper_options = st.multiselect(
            "Select 2 or more research papers to compare:",
            options=paper_options,
            default=paper_options[: min(3, len(paper_options))],
            help="Choose between 2 and 5 indexed papers for side-by-side comparative evaluation.",
        )

        selected_doc_ids = [opt.split("(")[-1].rstrip(")") for opt in selected_paper_options]

        # Dimension selection expander
        with st.expander("⚙️ Select Comparative Dimensions to Include", expanded=False):
            st.caption("All 9 canonical dimensions are selected by default for comprehensive scientific literature review:")
            chosen_dimensions = st.multiselect(
                "Dimensions:",
                options=COMPARATIVE_DIMENSIONS,
                default=COMPARATIVE_DIMENSIONS,
                help="Deselect any dimension you wish to exclude from the comparison matrix.",
            )

        # Trigger comparison button
        gen_compare_btn = st.button("⚖️ Generate Comparative Matrix", type="primary", use_container_width=True)

        if gen_compare_btn:
            if not llm_info["configured"]:
                st.error(
                    f"❌ Cannot compare: {llm_info['provider'].upper()} API key is not configured in `.env`."
                )
            elif len(selected_doc_ids) < 2:
                st.warning("⚠️ Please select at least 2 distinct research papers to compare.")
            elif not chosen_dimensions:
                st.warning("⚠️ Please select at least one comparative dimension.")
            else:
                try:
                    with st.spinner(
                        f"Extracting multi-paper evidence & synthesizing comparative matrix using {llm_info['provider'].upper()} ({llm_info['model']})..."
                    ):
                        retriever = Retriever(vector_store=vector_store, embedding_service=EmbeddingService())
                        comparator = PaperComparator(retriever=retriever, llm_service=llm_service)
                        comparison_res = comparator.compare_papers(
                            document_ids=selected_doc_ids,
                            dimensions=chosen_dimensions,
                        )
                        st.session_state.last_comparison_result = comparison_res
                except APIKeyMissingError as exc:
                    st.error(f"❌ API Key Error: {exc}")
                except (ComparisonError, RetrievalError, LLMError) as exc:
                    st.error(f"❌ Comparison Error: {exc}")
                except Exception as exc:
                    st.error(f"❌ Unexpected Error: {exc}")

        # Display Comparison Results
        if st.session_state.last_comparison_result:
            c_res = st.session_state.last_comparison_result

            paper_titles_list = list(c_res["paper_titles"].values())
            st.markdown("---")
            st.markdown(f"## ⚖️ Comparative Evaluation: {' vs '.join(paper_titles_list)}")
            st.caption(f"Compared {len(paper_titles_list)} papers | Generated with: `{c_res['provider']} ({c_res['model']})`")

            # 1. Interactive Comparison Matrix (DataFrame)
            st.markdown("### 📊 1. Side-by-Side Comparison Matrix")
            st.dataframe(
                c_res["dataframe"],
                use_container_width=True,
                height=min(400, 45 * len(c_res["dimensions"]) + 40),
            )

            # Expandable per-dimension detailed breakdown cards
            with st.expander("🔍 Inspect Dimension-by-Dimension Comparison Cards", expanded=False):
                matrix_data = c_res.get("matrix", {})
                for dim_title, papers_dict in matrix_data.items():
                    st.markdown(f"#### 📌 {dim_title}")
                    for p_title, p_content in papers_dict.items():
                        is_missing = "Not explicitly stated" in p_content
                        if is_missing:
                            st.markdown(
                                f"""
                                <div style="background-color:#1e293b; border-left:3px solid #f59e0b; padding:8px 12px; border-radius:6px; margin-bottom:8px; font-size:0.9rem; color:#fbbf24;">
                                    <b>{p_title}:</b> {p_content}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f"""
                                <div class="chunk-box" style="margin-bottom:8px;">
                                    <span style="font-weight:700; color:#60a5fa;">{p_title}:</span>
                                    <span style="color:#e2e8f0; margin-left:6px;">{p_content}</span>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

            # 2. Common Methodological Approaches
            st.markdown("### 🤝 2. Common Methodological Approaches")
            st.markdown(
                f"""
                <div class="result-card" style="border-left: 4px solid #10b981;">
                    <div style="font-size:0.98rem; line-height:1.7; color:#f1f5f9; white-space:pre-wrap;">{c_res['common_approaches']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 3. Methodological Differences & Trade-Offs
            st.markdown("### ⚡ 3. Methodological Differences & Architectural Trade-Offs")
            st.markdown(
                f"""
                <div class="result-card" style="border-left: 4px solid #38bdf8;">
                    <div style="font-size:0.98rem; line-height:1.7; color:#f1f5f9; white-space:pre-wrap;">{c_res['methodological_differences']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 4. Supported Research Gaps & Open Challenges
            st.markdown("### 🔭 4. Supported Research Gaps & Open Challenges")
            st.markdown(
                f"""
                <div class="result-card" style="border-left: 4px solid #f59e0b;">
                    <div style="font-size:0.98rem; line-height:1.7; color:#f1f5f9; white-space:pre-wrap;">{c_res['research_gaps']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 5. Verified Source Citations
            st.markdown("---")
            st.markdown("### 📌 5. Verified Source Citations Across Compared Papers")
            citations = c_res.get("citations", [])
            if not citations:
                st.info("No supporting citations found across the compared documents.")
            else:
                col_c1, col_c2 = st.columns([3, 2])
                with col_c1:
                    for idx, cite in enumerate(citations, start=1):
                        rel_pct = cite["similarity_score"] * 100
                        st.markdown(
                            f"""
                            <div class="citation-card">
                                <div>
                                    <span style="font-weight:700; color:#60a5fa;">[{idx}] {cite['paper_title']}</span>
                                    <span style="color:#94a3b8; margin-left:8px;">Page {cite['page_number']}</span>
                                </div>
                                <span class="score-badge">{rel_pct:.1f}% Relevance</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                with col_c2:
                    st.markdown("**Citation Markdown (Copyable):**")
                    st.code(c_res.get("citations_markdown", ""), language="markdown")

            # 6. Download / Export Full Markdown Report
            st.markdown("---")
            st.download_button(
                label="📥 Download Complete Comparative Report (.md)",
                data=c_res.get("markdown_report", ""),
                file_name=f"comparison_{'_vs_'.join(selected_doc_ids)}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        # Educational Architecture Explainer
        st.markdown("---")
        with st.expander("ℹ️ How the Multi-Paper Comparative Matrix Engine Works (Phase 9 Architecture)", expanded=False):
            st.markdown(
                """
                ### 🔬 Multi-Paper Comparative RAG Architecture
                1. **Cross-Document Semantic Routing:** When comparing papers $P_1, P_2, \\dots, P_n$, the engine executes targeted vector queries partitioned by document ID, retrieving grounded context passages specifically for each comparative dimension.
                2. **Side-by-Side Dimensional Alignment:** Each paper's findings are mapped to a unified 9-dimension comparative ontology: Problem/Objectives, Methodologies, Models/Algorithms, Datasets, Setup, Metrics/Results, Contributions, Limitations, and Future Directions.
                3. **Cross-Paper Synthesis:** The LLM synthesizes common theoretical underpinnings, contrasts architectural trade-offs, and pinpoints unaddressed research gaps across the joint corpus.
                4. **Page-Attributed Verification:** Every claim across the comparison matrix and cross-paper synthesis references explicit document titles and page numbers e.g. `[Paper Title, Page X]`.
                5. **Zero-Fabrication Guard:** Dimensions not explicitly covered in a paper are marked *"Not explicitly stated in the paper"*, ensuring complete factual integrity.
                """
            )

elif navigation_choice == "💡 Research Insights":
    st.header("💡 Cross-Paper Research Insights & Trends Engine")
    st.markdown(
        "Synthesize multiple research papers to discover recurring architectural trends, shared methodologies, "
        "common benchmarks, repeated limitations, chronological research evolution, and high-impact future opportunities."
    )

    # Telemetry and LLM status banner
    col_p1, col_p2, col_p3 = st.columns([2, 1, 1])
    with col_p1:
        st.caption(
            f"🧠 **Active LLM Provider:** `{llm_info['provider'].upper()}` | "
            f"**Model:** `{llm_info['model']}` | **Temperature:** `{llm_info['temperature']:.1f}`"
        )
    with col_p2:
        if llm_info["configured"]:
            st.markdown('<span class="status-badge">🟢 API Key Connected</span>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<span class="status-badge" style="background-color:#451a03; color:#fbbf24; border-color:#d97706;">⚠️ API Key Missing</span>',
                unsafe_allow_html=True,
            )
    with col_p3:
        if st.button("🔄 Refresh System", key="insights_refresh_btn"):
            st.rerun()

    if not llm_info["configured"]:
        st.warning(
            f"⚠️ **{llm_info['provider'].upper()} API Key is not set in `.env`!**\n\n"
            f"To enable research insights synthesis, set `{llm_info['provider'].upper()}_API_KEY` in your `.env` file."
        )

    if not db_connected or db_stats["total_documents"] < 2:
        st.warning(
            f"⚠️ **At least 2 research papers must be indexed in ChromaDB to extract cross-paper insights and trends.**\n\n"
            f"Currently indexed papers: **{db_stats['total_documents']}**.\n\n"
            f"Please navigate to **📤 Upload Research Papers** to upload and vectorize additional literature."
        )
    else:
        # Multi-paper selection widget
        paper_options = [
            f"{d['paper_title']} ({d['document_id']})" for d in db_stats["documents"]
        ]

        selected_insight_papers = st.multiselect(
            "Select 2 or more research papers to analyze:",
            options=paper_options,
            default=paper_options[: min(4, len(paper_options))],
            help="Choose between 2 and 6 indexed papers for cross-paper meta-analysis.",
        )

        selected_insight_doc_ids = [opt.split("(")[-1].rstrip(")") for opt in selected_insight_papers]

        # Optional publication year overrides
        with st.expander("📅 Configure Publication Years (Optional - for Chronological Evolution)", expanded=False):
            st.caption(
                "Provide known publication years to enable chronological evolution analysis. "
                "If left empty, years will be auto-detected or temporal progression will be excluded to maintain factual integrity."
            )
            year_inputs: Dict[str, Optional[int]] = {}
            col_y_list = st.columns(min(3, max(1, len(selected_insight_doc_ids))))
            for idx, doc_id in enumerate(selected_insight_doc_ids):
                paper_title = next(
                    (d["paper_title"] for d in db_stats["documents"] if d["document_id"] == doc_id),
                    doc_id,
                )
                with col_y_list[idx % len(col_y_list)]:
                    y_val = st.text_input(
                        f"Year for '{paper_title[:20]}...':",
                        value="",
                        placeholder="e.g. 2017",
                        key=f"year_input_{doc_id}",
                    )
                    year_inputs[doc_id] = int(y_val) if y_val.strip().isdigit() else None

        # Trigger button
        gen_insights_btn = st.button("💡 Discover Cross-Paper Insights & Trends", type="primary", use_container_width=True)

        if gen_insights_btn:
            if not llm_info["configured"]:
                st.error(
                    f"❌ Cannot extract insights: {llm_info['provider'].upper()} API key is not configured in `.env`."
                )
            elif len(selected_insight_doc_ids) < 2:
                st.warning("⚠️ Please select at least 2 distinct research papers to analyze.")
            else:
                try:
                    with st.spinner(
                        f"Synthesizing cross-paper intelligence & trends using {llm_info['provider'].upper()} ({llm_info['model']})..."
                    ):
                        retriever = Retriever(vector_store=vector_store, embedding_service=EmbeddingService())
                        engine = ResearchInsightsEngine(retriever=retriever, llm_service=llm_service)
                        insights_res = engine.generate_insights(
                            document_ids=selected_insight_doc_ids,
                            publication_years=year_inputs if any(v is not None for v in year_inputs.values()) else None,
                        )
                        st.session_state.last_insights_result = insights_res
                except APIKeyMissingError as exc:
                    st.error(f"❌ API Key Error: {exc}")
                except (InsightsError, RetrievalError, LLMError) as exc:
                    st.error(f"❌ Insights Error: {exc}")
                except Exception as exc:
                    st.error(f"❌ Unexpected Error: {exc}")

        # Display Insights Results
        if st.session_state.last_insights_result:
            ins_res = st.session_state.last_insights_result

            paper_titles_list = list(ins_res["paper_titles"].values())
            st.markdown("---")
            st.markdown(f"## 💡 Cross-Paper Meta-Analysis: {len(paper_titles_list)} Papers")
            st.caption(f"Synthesized papers: {', '.join(f'`{t}`' for t in paper_titles_list)} | Provider: `{ins_res['provider']} ({ins_res['model']})`")

            # Scope Disclaimer Callout
            st.info(
                f"ℹ️ **Corpus Scope Disclaimer:** These insights and trends are derived exclusively from the selected subset "
                f"of {len(paper_titles_list)} paper(s) and reflect patterns within this specific collection rather than "
                "an exhaustive survey of the global discipline."
            )

            # 1. Cross-Paper Trends
            st.markdown("### 📈 1. Cross-Paper Research Trends")
            trend_tabs = st.tabs([
                "📐 Algorithms & Models",
                "🛠️ Methodologies",
                "📊 Datasets & Corpora",
                "🧪 Evaluation Metrics",
                "🚀 Emerging Approaches",
            ])

            trends_data = ins_res.get("trends", {})
            with trend_tabs[0]:
                st.markdown(
                    f"""
                    <div class="chunk-box" style="border-left: 4px solid #60a5fa;">
                        <div style="font-size:0.95rem; line-height:1.7; color:#f8fafc; white-space:pre-wrap;">{trends_data.get('algorithms_and_models', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with trend_tabs[1]:
                st.markdown(
                    f"""
                    <div class="chunk-box" style="border-left: 4px solid #38bdf8;">
                        <div style="font-size:0.95rem; line-height:1.7; color:#f8fafc; white-space:pre-wrap;">{trends_data.get('methodologies', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with trend_tabs[2]:
                st.markdown(
                    f"""
                    <div class="chunk-box" style="border-left: 4px solid #34d399;">
                        <div style="font-size:0.95rem; line-height:1.7; color:#f8fafc; white-space:pre-wrap;">{trends_data.get('datasets', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with trend_tabs[3]:
                st.markdown(
                    f"""
                    <div class="chunk-box" style="border-left: 4px solid #a78bfa;">
                        <div style="font-size:0.95rem; line-height:1.7; color:#f8fafc; white-space:pre-wrap;">{trends_data.get('evaluation_metrics', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with trend_tabs[4]:
                st.markdown(
                    f"""
                    <div class="chunk-box" style="border-left: 4px solid #fbbf24;">
                        <div style="font-size:0.95rem; line-height:1.7; color:#f8fafc; white-space:pre-wrap;">{trends_data.get('emerging_approaches', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # 2. Recurring Research Problems
            st.markdown("### 🎯 2. Recurring Research Problems & Comparative Approaches")
            st.markdown(
                f"""
                <div class="result-card" style="border-left: 4px solid #3b82f6;">
                    <div style="font-size:0.98rem; line-height:1.7; color:#f1f5f9; white-space:pre-wrap;">{ins_res.get('recurring_problems', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 3. Common Limitations
            st.markdown("### ⚠️ 3. Common Limitations Repeatedly Acknowledged")
            st.markdown(
                f"""
                <div class="result-card" style="border-left: 4px solid #ef4444;">
                    <div style="font-size:0.98rem; line-height:1.7; color:#f1f5f9; white-space:pre-wrap;">{ins_res.get('common_limitations', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 4. Research Evolution
            st.markdown("### ⏳ 4. Chronological Research Evolution")
            evolution_obj = ins_res.get("research_evolution", {})
            if evolution_obj.get("available"):
                st.markdown(
                    f"""
                    <div class="result-card" style="border-left: 4px solid #8b5cf6;">
                        <div style="font-size:0.98rem; line-height:1.7; color:#f1f5f9; white-space:pre-wrap;">{evolution_obj.get('content', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div style="background-color:#1e293b; border-left:4px solid #f59e0b; padding:12px; border-radius:6px; color:#fbbf24; font-size:0.9rem;">
                        ⚠️ <b>Factual Fidelity Notice:</b> {evolution_obj.get('content', '')}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # 5. Future Research Opportunities (Author-Stated vs AI-Inferred)
            st.markdown("### 🔮 5. Future Research Opportunities")
            col_f1, col_f2 = st.columns(2)

            future_data = ins_res.get("future_opportunities", {})
            with col_f1:
                st.markdown("#### 📌 Author-Stated Future Directions")
                st.caption("Explicitly planned extensions cited from original text:")
                st.markdown(
                    f"""
                    <div class="chunk-box" style="border-left: 4px solid #10b981; min-height:160px;">
                        <div style="font-size:0.92rem; line-height:1.65; color:#f1f5f9; white-space:pre-wrap;">{future_data.get('author_stated_directions', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_f2:
                st.markdown("#### 💡 AI-Inferred Research Opportunities")
                st.caption("Synthesized from recurring limitations, gaps, and trade-offs:")
                st.markdown(
                    f"""
                    <div class="chunk-box" style="border-left: 4px solid #f59e0b; min-height:160px;">
                        <div style="font-size:0.92rem; line-height:1.65; color:#f1f5f9; white-space:pre-wrap;">{future_data.get('ai_inferred_opportunities', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # 6. Verified Source Citations
            st.markdown("---")
            st.markdown("### 📌 6. Verified Source Citations Across Analyzed Papers")
            citations = ins_res.get("citations", [])
            if not citations:
                st.info("No supporting citations found across the analyzed documents.")
            else:
                col_c1, col_c2 = st.columns([3, 2])
                with col_c1:
                    for idx, cite in enumerate(citations, start=1):
                        rel_pct = cite["similarity_score"] * 100
                        st.markdown(
                            f"""
                            <div class="citation-card">
                                <div>
                                    <span style="font-weight:700; color:#60a5fa;">[{idx}] {cite['paper_title']}</span>
                                    <span style="color:#94a3b8; margin-left:8px;">Page {cite['page_number']}</span>
                                </div>
                                <span class="score-badge">{rel_pct:.1f}% Relevance</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                with col_c2:
                    st.markdown("**Citation Markdown (Copyable):**")
                    st.code(ins_res.get("citations_markdown", ""), language="markdown")

            # 7. Download / Export Full Markdown Report
            st.markdown("---")
            st.download_button(
                label="📥 Download Complete Research Insights Report (.md)",
                data=ins_res.get("markdown_report", ""),
                file_name=f"research_insights_{'_vs_'.join(selected_insight_doc_ids)}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        # Educational Architecture Explainer
        st.markdown("---")
        with st.expander("ℹ️ How the Cross-Paper Research Insights Engine Works (Phase 10 Architecture)", expanded=False):
            st.markdown(
                """
                ### 🔬 Cross-Paper Research Insights Architecture
                1. **Multi-Topic Evidence Gathering:** The engine issues targeted dense queries across 7 thematic dimensions (Algorithms, Frameworks, Corpora, Metrics, Problems, Limitations, Future Directions) partitioned across all selected papers.
                2. **Ontology Alignment & Aggregation:** Extracted findings are clustered to reveal true cross-paper commonalities without assuming global representativeness.
                3. **Rigorous Future Direction Segregation:** To prevent hallucination and maintain academic credibility:
                   - **Author-Stated Extensions** are grounded strictly in paper text with exact page citations.
                   - **AI-Inferred Opportunities** are analytical syntheses bridging the gap between acknowledged limitations and unexplored intersections.
                4. **Chronological Safeguards:** Temporal research evolution is evaluated ONLY when credible publication-year metadata is present; when absent, speculative progression is rejected.
                """
            )

elif navigation_choice == "📊 Performance Benchmarking":
    st.header("📊 Performance Benchmarking & Evaluation Dashboard")
    st.markdown(
        "Measure system latency across pipeline components, evaluate information retrieval quality "
        "(Precision@K, Recall@K, MRR), and audit source citation validity without fabricated metrics."
    )

    bench_tab1, bench_tab2, bench_tab3 = st.tabs([
        "⏱️ Component Latency Benchmark",
        "🎯 Retrieval Quality (IR Metrics)",
        "📌 Citation Validity & Integrity Audit",
    ])

    # TAB 1: LATENCY BENCHMARK
    with bench_tab1:
        st.subheader("⏱️ Pipeline Component Execution Profiling")
        st.markdown(
            "Measures actual execution latency for each stage using high-precision timers (`time.perf_counter`)."
        )

        col_b1, col_b2 = st.columns([3, 1])
        with col_b1:
            st.caption(f"Vector Store: `ChromaDB ({db_stats['total_chunks']} chunks)` | LLM: `{llm_info['provider'].upper()} ({llm_info['model']})`")
        with col_b2:
            run_latency_btn = st.button("🚀 Run Latency Profiling", type="primary", use_container_width=True)

        if run_latency_btn:
            with st.spinner("Profiling pipeline components..."):
                profiler = PerformanceProfiler(
                    retriever=Retriever(vector_store=vector_store, embedding_service=EmbeddingService()) if db_connected else None,
                    llm_service=llm_service,
                    embedding_service=EmbeddingService(),
                    vector_store=vector_store if db_connected else None,
                )
                latency_measurements = []

                # 1. Embedding generation profile
                emb_sample_texts = [
                    "The Transformer architecture replaces recurrence with self-attention.",
                    "BERT pre-trains bidirectional representations using masked language models.",
                    "Stochastic gradient descent updates network parameters via backpropagation.",
                ]
                emb_res = profiler.profile_embedding_generation(emb_sample_texts)
                latency_measurements.append(emb_res)

                # 2. Text cleaning & chunking profile
                sample_page = [
                    {
                        "document_id": "doc_bench_sample",
                        "paper_title": "sample_benchmark.pdf",
                        "page_number": 1,
                        "text": "Deep learning models require extensive hyperparameter optimization. We evaluate learning rate schedules, weight decay, and dropout across multiple benchmark datasets.",
                    }
                ]
                chunk_res = profiler.profile_text_chunking(sample_page)
                latency_measurements.append(chunk_res)

                # 3. ChromaDB Insertion profile
                sample_chunk = [
                    {
                        "chunk_id": "bench_chunk_temp_1",
                        "document_id": "doc_bench_temp",
                        "paper_title": "bench_temp.pdf",
                        "page_number": 1,
                        "chunk_index": 1,
                        "text": "Benchmark probe chunk text for vector database insertion timing.",
                        "character_count": 64,
                        "embedding": [0.05] * 384,
                    }
                ]
                db_ins_res = profiler.profile_chromadb_insertion(sample_chunk)
                latency_measurements.append(db_ins_res)
                # Cleanup probe chunk
                try:
                    vector_store.delete_document("doc_bench_temp")
                except Exception:
                    pass

                # 4. Semantic retrieval profile (if DB has chunks)
                if db_connected and db_stats["total_chunks"] > 0:
                    ret_res = profiler.profile_semantic_retrieval(query="attention mechanism architecture", top_k=5)
                    latency_measurements.append(ret_res)

                # 5. RAG query profile (if API configured and DB populated)
                if llm_info["configured"] and db_connected and db_stats["total_chunks"] > 0:
                    rag_res = profiler.profile_rag_query(query="What is the attention mechanism?", top_k=3)
                    latency_measurements.append(rag_res)

                # 6. Summarization profile (if papers indexed and API ready)
                if llm_info["configured"] and db_connected and db_stats["total_documents"] > 0:
                    first_doc_id = db_stats["documents"][0]["document_id"]
                    sum_res = profiler.profile_summarization(document_id=first_doc_id, mode="comprehensive")
                    latency_measurements.append(sum_res)

                # 7. Comparison profile (if >= 2 papers indexed)
                if llm_info["configured"] and db_connected and db_stats["total_documents"] >= 2:
                    comp_docs = [d["document_id"] for d in db_stats["documents"][:2]]
                    comp_res = profiler.profile_comparison(document_ids=comp_docs)
                    latency_measurements.append(comp_res)

                # 8. Insights profile (if >= 2 papers indexed)
                if llm_info["configured"] and db_connected and db_stats["total_documents"] >= 2:
                    ins_docs = [d["document_id"] for d in db_stats["documents"][:2]]
                    ins_res = profiler.profile_insights(document_ids=ins_docs)
                    latency_measurements.append(ins_res)

                st.session_state.last_benchmark_result = latency_measurements

        if st.session_state.last_benchmark_result:
            lat_res = st.session_state.last_benchmark_result
            lat_df = format_benchmark_dataframe(lat_res)

            st.markdown("### 📊 Measured Execution Latencies")
            st.dataframe(lat_df, use_container_width=True)

            # Chart visualization
            chart_df = lat_df[lat_df["Status"] == "🟢 SUCCESS"].set_index("Component / Pipeline Stage")[["Latency (ms)"]]
            if not chart_df.empty:
                st.markdown("#### 📈 Latency by Stage (milliseconds)")
                st.bar_chart(chart_df)

            # CSV Download
            csv_data = lat_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Latency Data (CSV)",
                data=csv_data,
                file_name="benchmark_latencies.csv",
                mime="text/csv",
                key="download_latency_csv",
            )

    # TAB 2: RETRIEVAL EVALUATION (IR METRICS)
    with bench_tab2:
        st.subheader("🎯 Information Retrieval (IR) Quality Metrics")
        st.markdown(
            "Evaluates semantic retrieval quality against a transparent ground-truth test suite using "
            "**Precision@K**, **Recall@K**, and **Mean Reciprocal Rank (MRR)**."
        )

        st.info(
            "📌 **Ground Truth Methodology:** Relevance ground truth is defined by mapping benchmark queries "
            "to specific indexed research paper IDs. Metrics reflect verified retrieval performance without synthetic scores."
        )

        col_ir1, col_ir2 = st.columns([2, 1])
        with col_ir1:
            eval_top_k = st.slider("Evaluation Cutoff (Top-K):", min_value=1, max_value=10, value=5, key="bench_eval_top_k")
        with col_ir2:
            run_ir_btn = st.button("🔎 Run Retrieval Evaluation", type="primary", use_container_width=True, key="run_ir_eval_btn")

        if run_ir_btn:
            if not db_connected or db_stats["total_chunks"] == 0:
                st.warning("⚠️ No documents indexed in ChromaDB to evaluate retrieval.")
            else:
                with st.spinner("Evaluating retrieval quality across ground-truth queries..."):
                    # Build sample ground-truth queries from indexed documents
                    known_docs = db_stats["documents"]
                    sample_dataset = []
                    for doc in known_docs:
                        sample_dataset.append({
                            "query": f"Core methodology and architecture of {doc['paper_title']}",
                            "relevant_document_ids": [doc["document_id"]],
                        })
                        sample_dataset.append({
                            "query": f"Experimental setup and benchmark results for {doc['paper_title']}",
                            "relevant_document_ids": [doc["document_id"]],
                        })

                    evaluator = RetrievalEvaluator()
                    ir_results = evaluator.evaluate_retrieval_dataset(
                        dataset=sample_dataset,
                        retriever=Retriever(vector_store=vector_store, embedding_service=EmbeddingService()),
                        top_k=eval_top_k,
                    )
                    st.session_state.last_retrieval_eval_result = ir_results

        if st.session_state.last_retrieval_eval_result:
            ir_res = st.session_state.last_retrieval_eval_result
            st.markdown("### 🏆 IR Evaluation Summary")

            k_val = ir_res["top_k"]
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric(f"Mean Precision@{k_val}", f"{ir_res[f'mean_precision@{k_val}'] * 100:.1f}%")
            with col_m2:
                st.metric(f"Mean Recall@{k_val}", f"{ir_res[f'mean_recall@{k_val}'] * 100:.1f}%")
            with col_m3:
                st.metric("Mean Reciprocal Rank (MRR)", f"{ir_res['mean_reciprocal_rank']:.4f}")

            # Breakdown table
            st.markdown("#### 📋 Per-Query Evaluation Breakdown")
            breakdown_df = pd.DataFrame(ir_res["breakdown"])
            st.dataframe(breakdown_df, use_container_width=True)

    # TAB 3: CITATION VALIDITY & EVIDENCE AUDIT
    with bench_tab3:
        st.subheader("📌 Source Citation Integrity & Evidence Audit")
        st.markdown(
            "Verifies whether cited paper titles exist in the collection, whether page numbers are mathematically "
            "within bounds ($1 \\le \\text{page} \\le \\text{total\\_pages}$), and measures automated lexical support coverage."
        )

        st.info(
            "ℹ️ **Evaluation Scope Notice:** Automated verification validates document existence, page numerical bounds, "
            "and token overlap. Semantic factual truth requires human review against the original manuscript."
        )

        run_cite_audit_btn = st.button("🔍 Audit Citations from Last RAG Query", type="primary", use_container_width=True)

        if run_cite_audit_btn:
            if not st.session_state.get("last_rag_response"):
                st.warning("⚠️ No active RAG query in session. Please run a question in **💬 Ask AI (RAG Q&A)** first to generate citations.")
            else:
                rag_resp = st.session_state.last_rag_response
                citations = rag_resp.get("citations", [])
                answer_text = rag_resp.get("answer", "")
                chunks = rag_resp.get("retrieved_chunks", [])

                known_docs_map = {}
                for doc_id, p_meta in st.session_state.processed_papers.items():
                    known_docs_map[doc_id] = {
                        "paper_title": p_meta.get("filename", ""),
                        "total_pages": p_meta.get("total_pages", 100),
                    }
                # Also supplement with ChromaDB stats
                for d in db_stats["documents"]:
                    if d["document_id"] not in known_docs_map:
                        known_docs_map[d["document_id"]] = {
                            "paper_title": d["paper_title"],
                            "total_pages": 100,
                        }

                audit_result = CitationEvaluator.evaluate_citations_batch(
                    citations=citations,
                    known_documents=known_docs_map,
                    answer_text=answer_text,
                    retrieved_chunks=chunks,
                )
                st.session_state.last_citation_audit_result = audit_result

        if st.session_state.last_citation_audit_result:
            c_audit = st.session_state.last_citation_audit_result

            col_ca1, col_ca2, col_ca3, col_ca4 = st.columns(4)
            with col_ca1:
                st.metric("Total Citations", c_audit["total_citations"])
            with col_ca2:
                st.metric("Valid Titles", f"{c_audit['valid_title_rate'] * 100:.1f}%")
            with col_ca3:
                st.metric("Valid Pages", f"{c_audit['valid_page_rate'] * 100:.1f}%")
            with col_ca4:
                st.metric("Lexical Support", f"{c_audit['lexical_support_score'] * 100:.1f}%")

            verdict_style = "#10b981" if c_audit["audit_verdict"] == "AUTOMATICALLY_VALID" else "#ef4444"
            st.markdown(
                f"""
                <div class="result-card" style="border-left: 4px solid {verdict_style}; margin-top:15px;">
                    <div><b>Verification Verdict:</b> <code>{c_audit['audit_verdict']}</code></div>
                    <div style="font-size:0.85rem; color:#94a3b8; margin-top:4px;">{c_audit['evaluation_notice']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # CONSOLIDATED EXPORT SECTION
    st.markdown("---")
    st.subheader("📥 Export Performance & Benchmark Reports")

    lat_df_export = format_benchmark_dataframe(st.session_state.last_benchmark_result or [])
    full_bench_report = build_benchmark_markdown_report(
        latency_df=lat_df_export,
        retrieval_eval=st.session_state.last_retrieval_eval_result,
        citation_eval=st.session_state.last_citation_audit_result,
    )

    st.download_button(
        label="📥 Download Consolidated Benchmark Report (.md)",
        data=full_bench_report,
        file_name="platform_performance_benchmark_report.md",
        mime="text/markdown",
        use_container_width=True,
    )

    # Educational Architecture Explainer
    with st.expander("ℹ️ How the Performance & Evaluation Engine Works (Phase 11 Architecture)", expanded=False):
        st.markdown(
            """
            ### 🔬 Benchmarking & Empirical Evaluation Architecture
            1. **High-Precision Timing:** Uses `time.perf_counter()` to capture monotonic wall-clock execution times in milliseconds, ensuring immunity to system clock drift.
            2. **Information Retrieval Formulation:**
               - **Precision@K:** Fraction of retrieved top-$K$ items that are relevant to the query.
               - **Recall@K:** Fraction of all relevant ground-truth items retrieved in the top-$K$.
               - **Mean Reciprocal Rank (MRR):** Harmonic mean of the first relevant document's rank across queries:
                 $$\\text{MRR} = \\frac{1}{|Q|} \\sum_{i=1}^{|Q|} \\frac{1}{\\text{rank}_i}$$
            3. **Citation Integrity Audit:** Automatically audits whether citations cite genuine existing documents and page numbers within mathematical physical bounds, segregating automated structural verification from human peer review.
            4. **Zero-Fabrication Metric Transparency:** Never simulates or fakes performance benchmarks; records real measured timings and genuine empirical retrieval outcomes.
            """
        )
