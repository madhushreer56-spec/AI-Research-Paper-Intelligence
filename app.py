"""
AI Research Paper Intelligence Platform
Main Streamlit Application Entrypoint.

Author: AI Engineer & Technical Mentor
Phase 3: Text Cleaning, Sliding-Window Chunking & Metadata Preservation
"""

import streamlit as st
from pathlib import Path

from config.settings import (
    UPLOAD_DIR,
    CHROMA_DIR,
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
        font-size: 1.5rem;
        font-weight: 700;
        color: #4da6ff;
    }
    .metric-label {
        font-size: 0.8rem;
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

# -----------------------------------------------------------------------------
# 3. Sidebar Navigation & System Telemetry
# -----------------------------------------------------------------------------
total_papers = len(st.session_state.processed_papers)
total_pages = sum(p["total_pages"] for p in st.session_state.processed_papers.values())
total_chars = sum(p["total_characters"] for p in st.session_state.processed_papers.values())
total_chunks = sum(len(c) for c in st.session_state.paper_chunks.values())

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
    col_sb1, col_sb2, col_sb3 = st.columns(3)
    with col_sb1:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-number">{total_papers}</div>
                <div class="metric-label">Papers</div>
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
    with col_sb3:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-number">{total_chunks}</div>
                <div class="metric-label">Chunks</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("⚙️ System Configuration")
    st.write(f"**Embedding Model:** `{EMBEDDING_MODEL_NAME}`")
    st.write(f"**LLM Provider:** `{LLM_PROVIDER.upper()}`")
    st.write(f"**Default Chunk Size:** `{CHUNK_SIZE}` chars")
    st.write(f"**Default Overlap:** `{CHUNK_OVERLAP}` chars")

    st.markdown("---")
    st.markdown(
        "<div style='font-size: 0.8rem; color: #888;'>"
        "<b>Phase 3 Active:</b> Text cleaning, sliding-window chunking, and metadata preservation active."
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
            Chunk --> Embed[5. Sentence-Transformers Embeddings]
            Embed --> VectorDB[(6. ChromaDB Persistent Vector Store)]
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
        4. **Query & Chat (Phase 6):** Ask domain-specific research questions with verifiable page citations.
        """
    )

elif navigation_choice == "📤 Upload Research Papers":
    st.header("📤 Research Paper Upload, Ingestion & Chunking")
    st.markdown(
        "Upload one or more academic research papers in PDF format. "
        "The system validates document headers, checks encryption and integrity, "
        "stores files safely without overwrite collisions, extracts page text, and "
        "generates overlapping chunks tagged with page metadata."
    )

    # 1. PDF Upload widget supporting multi-file uploads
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

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        process_clicked = st.button("⚡ Extract & Process", type="primary", use_container_width=True)
    with col_btn2:
        if st.session_state.processed_papers:
            if st.button("🗑️ Clear Extracted Papers & Chunks", use_container_width=False):
                st.session_state.processed_papers = {}
                st.session_state.paper_chunks = {}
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
                        # Extract and persist safely
                        result = processor.process_and_save_upload(
                            filename=file_name,
                            file_bytes=file_bytes,
                        )
                        doc_id = result["doc_id"]
                        st.session_state.processed_papers[doc_id] = result

                        # Generate chunks immediately with configured hyperparameters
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
                st.success(f"✅ Successfully ingested {success_count} research paper(s) and generated chunks!")
                st.rerun()

    # 3. Display Repository of Ingested Research Papers
    st.markdown("---")
    st.subheader(f"📚 Ingested Research Papers ({len(st.session_state.processed_papers)})")

    if not st.session_state.processed_papers:
        st.info("No research papers uploaded yet. Select PDF files above and click **⚡ Extract & Process**.")
    else:
        # Display summary telemetry cards
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("Total Documents", len(st.session_state.processed_papers))
        with col_m2:
            st.metric("Total Pages Extracted", total_pages)
        with col_m3:
            st.metric("Total Characters Extracted", f"{total_chars:,}")
        with col_m4:
            st.metric("Total Chunks Created", f"{total_chunks:,}")

        st.markdown("### 📄 Document Inspection, Page Viewer & Semantic Chunks")
        for doc_id, doc_data in st.session_state.processed_papers.items():
            doc_chunks = st.session_state.paper_chunks.get(doc_id, [])
            expander_title = (
                f"📑 {doc_data['filename']}  —  "
                f"{doc_data['total_pages']} Page(s) | "
                f"{len(doc_chunks)} Chunk(s) | "
                f"{doc_data['total_characters']:,} Chars"
            )
            with st.expander(expander_title, expanded=False):
                col_info1, col_info2, col_info3 = st.columns(3)
                with col_info1:
                    st.write(f"**Document ID:** `{doc_data['doc_id']}`")
                with col_info2:
                    st.write(f"**Stored Name:** `{doc_data.get('stored_filename', doc_data['filename'])}`")
                with col_info3:
                    st.write(f"**Total Chunks:** `{len(doc_chunks)}`")

                st.caption(f"**Saved Filepath:** `{doc_data.get('saved_path', 'N/A')}`")

                # Action to re-chunk document if hyperparameters changed
                if st.button(f"🔄 Re-Chunk '{doc_data['filename']}' with current settings", key=f"rechunk_{doc_id}"):
                    chunker = TextChunker(chunk_size=ui_chunk_size, chunk_overlap=ui_chunk_overlap)
                    st.session_state.paper_chunks[doc_id] = chunker.chunk_document(doc_data)
                    st.success(f"Generated {len(st.session_state.paper_chunks[doc_id])} chunks!")
                    st.rerun()

                # Tabbed inspection: Original Page Text vs Generated Chunks
                tab_pages, tab_chunks = st.tabs(["📄 Extracted Page Text", f"🧩 Semantic Chunks ({len(doc_chunks)})"])

                with tab_pages:
                    if doc_data.get("is_empty"):
                        st.warning(
                            "⚠️ No selectable text extracted. This paper may contain scanned pages or image-only content."
                        )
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

                        st.markdown(
                            f"**Page {page_data['page_number']} Raw Text** "
                            f"*(Characters: {page_data['character_count']:,})*"
                        )
                        st.text_area(
                            label=f"Text content of Page {page_data['page_number']}",
                            value=page_data["text"] if page_data["text"].strip() else "[No text on this page]",
                            height=200,
                            disabled=True,
                            key=f"text_area_{doc_id}_{selected_page_num}",
                        )

                with tab_chunks:
                    if not doc_chunks:
                        st.info("No chunks generated for this document yet.")
                    else:
                        # Filter chunks by page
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

                        # Display chunks in clean card boxes
                        for c in filtered_chunks[:30]:  # Cap display at 30 chunks per page view for UI responsiveness
                            st.markdown(
                                f"""
                                <div class="chunk-box">
                                    <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                                        <span class="tech-pill"><b>{c['chunk_id']}</b></span>
                                        <span class="tech-pill">Page {c['page_number']} | Chunk #{c['chunk_index']} | {c['character_count']} chars</span>
                                    </div>
                                    <div style="font-size:0.9rem; color:#e2e8f0; white-space:pre-wrap;">{c['text']}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                        if len(filtered_chunks) > 30:
                            st.info(f"Showing first 30 chunks. {len(filtered_chunks) - 30} more chunks exist.")

elif navigation_choice == "💬 Ask AI (RAG Q&A)":
    st.header("💬 Ask AI: Grounded Research Paper Q&A")
    st.markdown(
        "Ask questions grounded strictly in the contents of your uploaded research papers. "
        "Answers include verifiable page citations."
    )
    st.chat_message("assistant").write(
        "Hello! Once you index papers in Phase 2-5, I will retrieve relevant passages "
        "from ChromaDB and answer your queries with exact page citations."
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
