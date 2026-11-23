"""
AI Research Paper Intelligence Platform
Main Streamlit Application Entrypoint.

Author: AI Engineer & Technical Mentor
Phase 5: ChromaDB Integration and Vector Database Storage
"""

import streamlit as st
import numpy as np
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
            "📑 Paper Summarization",
            "⚖️ Compare Papers",
            "💡 Research Insights",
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
    st.write(f"**LLM Provider:** `{LLM_PROVIDER.upper()}`")

    st.markdown("---")
    st.markdown(
        "<div style='font-size: 0.8rem; color: #888;'>"
        "<b>Phase 5 Active:</b> ChromaDB persistent vector database online."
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
            QEmbed --> Search[Semantic Vector Search]
            VectorDB -.-> Search
            Search --> Context[Ranked Context Chunks + Citations]
            Context --> LLM[7. Configured LLM Engine]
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
        5. **Query & Chat (Phase 6):** Ask domain-specific research questions with verifiable page citations.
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

            # Check if this document exists in ChromaDB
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
    st.header("💬 Ask AI: Grounded Research Paper Q&A")
    st.markdown(
        "Ask questions grounded strictly in the contents of your uploaded research papers. "
        "Answers include verifiable page citations."
    )
    st.chat_message("assistant").write(
        "Hello! Chunks and embeddings are now active in ChromaDB. In **Phase 6**, "
        "I will connect retrieval to the LLM to provide grounded answers with citations!"
    )
    user_query = st.chat_input("Ask a research question (e.g., 'What loss function was proposed in the paper?')")
    if user_query:
        st.chat_message("user").write(user_query)
        st.chat_message("assistant").write(
            "⏳ *RAG query engine pipeline will be activated in Phase 6.*"
        )

elif navigation_choice == "📑 Paper Summarization":
    st.header("📑 Canonical Research Paper Summarization")
    st.markdown(
        "Extract structured, evidence-backed summaries across 8 dimensions without hallucinated claims."
    )
    st.info("ℹ️ Paper summarization engine will be activated in **Phase 8**.")

elif navigation_choice == "⚖️ Compare Papers":
    st.header("⚖️ Multi-Paper Comparative Matrix")
    st.markdown(
        "Select two or more papers to generate side-by-side comparative evaluations of methodologies, datasets, and results."
    )
    st.info("ℹ️ Comparative analysis module will be activated in **Phase 9**.")

elif navigation_choice == "💡 Research Insights":
    st.header("💡 Cross-Paper Research Insights & Trends")
    st.markdown(
        "Identify recurring themes, shared methodologies, benchmark datasets, and explicitly cited open challenges."
    )
    st.info("ℹ️ Research insights extraction engine will be activated in **Phase 10**.")
