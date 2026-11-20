"""
AI Research Paper Intelligence Platform
Main Streamlit Application Entrypoint.

Author: AI Engineer & Technical Mentor
Phase 1: Foundation, Workspace Architecture, and Navigation Framework
"""

import streamlit as st
from pathlib import Path
from config.settings import UPLOAD_DIR, CHROMA_DIR, EMBEDDING_MODEL_NAME, LLM_PROVIDER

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
    /* Metric and Card Box */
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
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 2. Sidebar Navigation & System Telemetry
# -----------------------------------------------------------------------------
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
    st.subheader("⚙️ System Configuration")
    st.write(f"**Embedding Model:** `{EMBEDDING_MODEL_NAME}`")
    st.write(f"**LLM Provider:** `{LLM_PROVIDER.upper()}`")
    st.write(f"**Vector Store:** `ChromaDB (Local)`")

    st.markdown("---")
    st.markdown(
        "<div style='font-size: 0.8rem; color: #888;'>"
        "<b>Phase 1 Ready:</b> Core application environment and navigation framework active."
        "</div>",
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# 3. Main Views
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
        1. **Upload Papers:** Go to **Upload Research Papers** and upload your scientific PDFs.
        2. **Process & Vectorize:** The platform extracts page text, creates overlapping chunks, and registers vector embeddings in ChromaDB.
        3. **Query & Chat:** Ask domain-specific research questions in **Ask AI** and inspect direct page references.
        4. **Summarize & Compare:** Generate structured paper breakdowns or cross-analyze multiple papers simultaneously.
        """
    )

elif navigation_choice == "📤 Upload Research Papers":
    st.header("📤 Research Paper Upload & Ingestion")
    st.markdown(
        "Upload one or more academic research papers in PDF format. "
        "The system validates files, extracts page-wise text, and generates semantic chunks."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF research papers",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload standard academic papers formatted as PDF files.",
    )

    if uploaded_files:
        st.info(f"📁 {len(uploaded_files)} paper(s) staged for processing.")
        for f in uploaded_files:
            st.markdown(f"- **{f.name}** ({f.size / 1024:.1f} KB)")
        st.warning("⚠️ Text extraction and vector indexing will be activated in **Phase 2 & Phase 3**.")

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
