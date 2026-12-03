"""
ResearchMate AI: Your Personal AI-Powered Research Assistant.

A modern, production-grade conversational AI platform for scientific research analysis.
Features automatic background document ingestion, zero manual technical buttons,
persistent conversations, verifiable page citations, and specialized research synthesis.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import streamlit as st

from config.settings import (
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    LLM_PROVIDER,
    UPLOAD_DIR,
)
from src.comparator import (
    COMPARATIVE_DIMENSIONS,
    ComparisonError,
    InsufficientPapersError as ComparatorInsufficientPapersError,
    PaperComparator,
)
from src.conversation_store import ConversationStore
from src.document_manager import DocumentManager, ScannedPDFError
from src.insights import (
    InsufficientPapersError as InsightsInsufficientPapersError,
    ResearchInsightsEngine,
)
from src.llm_service import (
    APIKeyMissingError,
    AuthenticationError,
    LLMError,
    LLMService,
    ModelNotFoundError,
    RateLimitError,
)
from src.pdf_processor import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    InvalidPDFError,
    PDFProcessingError,
)
from src.rag_pipeline import RAGPipeline
from src.research_tools import ResearchToolsEngine
from src.summarizer import (
    CANONICAL_DIMENSIONS,
    DIMENSION_TITLES,
    PaperNotFoundError,
    PaperSummarizer,
)
from utils.citations import format_citations_markdown

# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="ResearchMate AI — Your Personal AI-Powered Research Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* SaaS Dark Theme */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0b1120;
        border-right: 1px solid #1e293b;
    }
    
    /* Branding */
    .brand-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #38bdf8;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 2px;
    }
    .brand-tagline {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-bottom: 20px;
    }
    
    /* Attachment Chip */
    .paper-chips-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 14px;
    }
    .paper-chip {
        display: inline-flex;
        align-items: center;
        max-width: 100%;
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.84rem;
        color: #e2e8f0;
        gap: 8px;
    }
    .paper-chip-title {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        max-width: 340px;
    }
    .paper-chip-ready {
        color: #4ade80;
        font-size: 0.72rem;
        font-weight: 600;
        flex-shrink: 0;
        white-space: nowrap;
    }

    /* Prevent ellipsis clipping on Research Tools buttons */
    div[data-testid="stButton"] > button p {
        font-size: 0.88rem;
        white-space: nowrap;
    }
    
    /* Action Card */
    .action-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 12px 14px;
        text-align: center;
        transition: all 0.2s ease-in-out;
    }
    .action-card:hover {
        border-color: #38bdf8;
        background-color: #243247;
    }
    
    /* Citation Pill */
    .citation-pill {
        display: inline-block;
        background-color: #0c4a6e;
        color: #7dd3fc;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
        margin-top: 4px;
        border: 1px solid #0284c7;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 2. Service Singletons Initialization
# -----------------------------------------------------------------------------
@st.cache_resource
def get_services():
    """Initialize and cache core backend services."""
    conv_store = ConversationStore()
    doc_manager = DocumentManager()
    rag_pipeline = RAGPipeline()
    summarizer = PaperSummarizer()
    comparator = PaperComparator()
    insights_engine = ResearchInsightsEngine()
    research_tools = ResearchToolsEngine()
    llm_service = LLMService()
    return {
        "conv_store": conv_store,
        "doc_manager": doc_manager,
        "rag_pipeline": rag_pipeline,
        "summarizer": summarizer,
        "comparator": comparator,
        "insights_engine": insights_engine,
        "research_tools": research_tools,
        "llm_service": llm_service,
    }


services = get_services()
conv_store: ConversationStore = services["conv_store"]
doc_manager: DocumentManager = services["doc_manager"]
rag_pipeline: RAGPipeline = services["rag_pipeline"]
summarizer: PaperSummarizer = services["summarizer"]
comparator: PaperComparator = services["comparator"]
insights_engine: ResearchInsightsEngine = services["insights_engine"]
research_tools: ResearchToolsEngine = services["research_tools"]
llm_service: LLMService = services["llm_service"]

# -----------------------------------------------------------------------------
# 3. Synchronized Document Registry (Single Source of Truth)
# -----------------------------------------------------------------------------
def sync_document_registry() -> Dict[str, Dict[str, Any]]:
    """
    Establish one reliable source of truth for all successfully processed documents.
    Synchronizes in-memory st.session_state.document_registry with ChromaDB persistent state.
    """
    try:
        papers = doc_manager.get_indexed_papers()
    except Exception:
        papers = []

    registry = {p["document_id"]: p for p in papers if p.get("document_id")}
    st.session_state.document_registry = registry
    return registry


if "document_registry" not in st.session_state:
    st.session_state.document_registry = {}

document_registry = sync_document_registry()
total_indexed_papers = len(document_registry)

# Session state initialization
if "conversation_id" not in st.session_state:
    recent_convs = conv_store.list_conversations()
    if recent_convs:
        st.session_state.conversation_id = recent_convs[0]["id"]
    else:
        st.session_state.conversation_id = conv_store.create_conversation(title="New Research Chat")

if "active_query_action" not in st.session_state:
    st.session_state.active_query_action = None

if "selected_focus_doc_id" not in st.session_state:
    st.session_state.selected_focus_doc_id = (
        next(iter(document_registry.keys())) if document_registry else None
    )
elif document_registry and st.session_state.selected_focus_doc_id not in document_registry:
    st.session_state.selected_focus_doc_id = next(iter(document_registry.keys()))
elif not document_registry:
    st.session_state.selected_focus_doc_id = None

# -----------------------------------------------------------------------------
# 4. Left Sidebar (Branding, Chats, Uploaded Papers, Settings)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand-title">🎓 ResearchMate AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-tagline">Your Personal AI-Powered Research Assistant</div>',
        unsafe_allow_html=True,
    )

    # ➕ New Research Chat
    if st.button("➕ New Research Chat", use_container_width=True, type="primary"):
        new_id = conv_store.create_conversation(title="New Research Chat")
        st.session_state.conversation_id = new_id
        st.session_state.active_query_action = None
        st.rerun()

    st.markdown("---")

    # Recent Conversations Section (ChatGPT-style clickable session list)
    st.markdown("##### 💬 Recent Conversations")
    conversations = conv_store.list_conversations()

    if conversations:
        valid_ids = {c["id"] for c in conversations}
        if st.session_state.conversation_id not in valid_ids:
            st.session_state.conversation_id = conversations[0]["id"]

        for c in conversations[:10]:
            cid = c["id"]
            is_active = cid == st.session_state.conversation_id
            label_title = c["title"] if len(c["title"]) <= 30 else c["title"][:28] + "…"
            btn_label = f"💬 {label_title}"
            if st.button(
                btn_label,
                key=f"nav_conv_{cid}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                if not is_active:
                    st.session_state.conversation_id = cid
                    st.session_state.active_query_action = None
                    st.rerun()

        # Rename & Delete Conversation
        with st.expander("⚙️ Manage Active Chat", expanded=False):
            active_conv = conv_store.get_conversation(st.session_state.conversation_id)
            curr_title = active_conv["title"] if active_conv else "Research Chat"
            rename_val = st.text_input("Rename Chat", value=curr_title, key="rename_input")
            if st.button("Save Name", use_container_width=True):
                if rename_val.strip():
                    conv_store.rename_conversation(st.session_state.conversation_id, rename_val.strip())
                    st.rerun()

            if st.button("🗑️ Delete Chat", use_container_width=True):
                conv_store.delete_conversation(st.session_state.conversation_id)
                rem = conv_store.list_conversations()
                next_id = rem[0]["id"] if rem else conv_store.create_conversation("New Research Chat")
                st.session_state.conversation_id = next_id
                st.rerun()
    else:
        st.caption("No conversations yet.")

    st.markdown("---")

    # Uploaded Research Papers Section
    st.markdown(f"##### 📚 Uploaded Research Papers ({total_indexed_papers})")

    if document_registry:
        for p_id, paper in list(document_registry.items()):
            p_title = paper.get("paper_title", "Untitled Paper")
            col_doc1, col_doc2 = st.columns([4, 1])
            with col_doc1:
                st.markdown(
                    f"""
                    <div style="font-size:0.83rem; font-weight:500; color:#e2e8f0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="{p_title}">
                        📄 {p_title}
                    </div>
                    <div style="font-size:0.72rem; color:#4ade80;">● Ready for AI</div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_doc2:
                if st.button("✕", key=f"del_sidebar_{p_id}", help=f"Remove '{p_title}' from library"):
                    doc_manager.delete_paper(p_id)
                    st.session_state.document_registry.pop(p_id, None)
                    sync_document_registry()
                    st.toast(f"Removed '{p_title}' from library.")
                    st.rerun()
    else:
        st.info("No research papers uploaded yet. Drag & drop a PDF in the chat to begin!")

    st.markdown("---")

    # Settings & Grounding Telemetry
    with st.expander("⚙️ System Status", expanded=False):
        provider_info = llm_service.get_provider_info()
        st.write(f"**AI Engine:** `{provider_info['provider'].upper()}`")
        st.write(f"**Model:** `{provider_info['model']}`")
        status_text = "🟢 Active" if provider_info["configured"] else "⚠️ API Key Missing"
        st.write(f"**Status:** {status_text}")
        st.caption("Deterministic academic mode active (temperature=0.0). Answers strictly cite uploaded research papers.")

# -----------------------------------------------------------------------------
# 5. Main Chat Interface
# -----------------------------------------------------------------------------
conv_id = st.session_state.conversation_id
active_conv = conv_store.get_conversation(conv_id)
chat_title = active_conv["title"] if active_conv else "Research Chat"

st.markdown(f"### 💬 {chat_title}")

# -----------------------------------------------------------------------------
# 6. Automatic PDF Upload & Background Ingestion (No Buttons Required!)
# -----------------------------------------------------------------------------
uploaded_files = st.file_uploader(
    "📎 Attach Research Papers (PDF) — Automatically analyzed and indexed",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload research papers in PDF format. The backend automatically extracts, chunks, vectorizes, and indexes them without needing manual buttons.",
)

# Detect and process any newly uploaded PDFs automatically
if uploaded_files:
    indexed_titles = {doc.get("paper_title") for doc in document_registry.values()}
    new_files = [f for f in uploaded_files if f.name not in indexed_titles]

    if new_files:
        status_box = st.empty()
        progress_bar = st.progress(0.0)

        for idx, f in enumerate(new_files):
            filename = f.name
            file_bytes = f.getvalue()

            def update_progress(msg: str, val: float):
                # Map friendly backend messages without technical jargon
                user_msg = msg
                if "chunk" in msg.lower() or "vector" in msg.lower() or "embed" in msg.lower():
                    user_msg = "Preparing document for AI analysis..."
                elif "processing" in msg.lower() or "extracting" in msg.lower():
                    user_msg = "Reading research paper..."
                status_box.info(f"⏳ **{filename}:** {user_msg}")
                progress_bar.progress(val)

            try:
                res = doc_manager.ingest_pdf(
                    filename=filename,
                    file_bytes=file_bytes,
                    progress_callback=update_progress,
                )
                st.session_state.document_registry[res["document_id"]] = res
                st.toast(f"✅ '{filename}' is ready! You can now ask questions.")
            except ScannedPDFError as exc:
                st.warning(f"⚠️ {str(exc)}")
            except EncryptedPDFError as exc:
                st.error(f"🔒 {str(exc)}")
            except InvalidPDFError as exc:
                st.error(f"❌ Invalid PDF: {str(exc)}")
            except CorruptedPDFError as exc:
                st.error(f"❌ Corrupted file: {str(exc)}")
            except EmptyPDFError as exc:
                st.error(f"❌ Empty file: {str(exc)}")
            except Exception as exc:
                st.error(f"❌ Processing failed for '{filename}': {str(exc)}")

        progress_bar.empty()
        status_box.empty()
        sync_document_registry()
        st.rerun()

# Display uploaded papers as wrapped attachment chips (prevent horizontal overflow)
if document_registry:
    chips_html = '<div class="paper-chips-wrap">'
    for p_id, p in document_registry.items():
        title = p.get("paper_title", "Untitled")
        chips_html += (
            f'<span class="paper-chip" title="{title}">'
            f'<span class="paper-chip-title">📄 {title}</span>'
            f'<span class="paper-chip-ready">● Ready</span>'
            f'</span>'
        )
    chips_html += '</div>'
    st.markdown(chips_html, unsafe_allow_html=True)

    # Clean single-paper focus selector when multiple papers are loaded
    if total_indexed_papers >= 2:
        doc_id_opts = list(document_registry.keys())
        st.selectbox(
            "Active Paper for Single-Paper Summary / Methodology",
            options=doc_id_opts,
            format_func=lambda d: f"📄 {document_registry[d].get('paper_title', d)}",
            key="selected_focus_doc_id",
            help="Select which paper to target for Summarize Paper or Methodology tools. Compare, Literature Review, Research Gaps, and Chat automatically inspect all uploaded papers.",
        )

# -----------------------------------------------------------------------------
# 7. Research Action Bar (Instant Academic Commands)
# -----------------------------------------------------------------------------
st.markdown("##### 🔬 Research Tools")
col_a1, col_a2, col_a3, col_a4 = st.columns(4)
with col_a1:
    if st.button("📑 Summarize", use_container_width=True, help="Generate a comprehensive structured academic summary for the active paper"):
        st.session_state.active_query_action = "summarize"
    if st.button("🔬 Methodology", use_container_width=True, help="Examine mathematical formulation, algorithms, and technical pipeline"):
        st.session_state.active_query_action = "methodology"
with col_a2:
    compare_disabled = total_indexed_papers < 2
    compare_help = "Side-by-side comparative matrix across uploaded papers" if not compare_disabled else "Upload at least 2 papers to enable comparison"
    if st.button("⚖️ Compare", use_container_width=True, disabled=compare_disabled, help=compare_help):
        st.session_state.active_query_action = "compare"
    if st.button("🔍 Gaps", use_container_width=True, help="Uncover author limitations, challenges, and unexplored research gaps"):
        st.session_state.active_query_action = "gaps"
with col_a3:
    if st.button("📖 Lit Review", use_container_width=True, help="Formal 8-part academic literature review across all uploaded papers"):
        st.session_state.active_query_action = "lit_review"
    if st.button("💡 Findings", use_container_width=True, help="Extract core empirical findings, benchmarks, and novel contributions"):
        st.session_state.active_query_action = "findings"
with col_a4:
    if st.button("📘 Plain Guide", use_container_width=True, help="Clear conceptual explanation of the active paper's methodology"):
        st.session_state.active_query_action = "explain_simply"
    if st.button("🎯 Quiz", use_container_width=True, help="Interactive self-assessment quiz with answers and explanations"):
        st.session_state.active_query_action = "quiz"

st.markdown("---")

# -----------------------------------------------------------------------------
# 8. Chat Message History & Empty State
# -----------------------------------------------------------------------------
messages = conv_store.get_messages(conv_id)

# Empty State: Welcome banner and Suggested Research Inquiries
if not messages and not st.session_state.active_query_action:
    st.markdown(
        """
        <div style="text-align: center; padding: 30px 15px 20px 15px;">
            <h1 style="color: #38bdf8; margin-bottom: 8px;">Welcome to ResearchMate AI</h1>
            <p style="color: #94a3b8; font-size: 1.05rem; max-width: 650px; margin: 0 auto;">
                Your Personal AI-Powered Research Assistant. Upload academic PDFs above, ask questions, 
                and synthesize literature with verifiable in-text page citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### 💡 Suggested Research Inquiries")
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        if st.button("📑 Summarize Paper", use_container_width=True, help="Generate a structured academic summary"):
            st.session_state.active_query_action = "summarize"
            st.rerun()
        if st.button("🔬 Examine Methodology", use_container_width=True, help="Examine proposed frameworks and algorithms"):
            st.session_state.active_query_action = "methodology"
            st.rerun()
    with col_p2:
        if st.button("📊 Main Findings", use_container_width=True, help="Key experimental results and contributions"):
            st.session_state.active_query_action = "findings"
            st.rerun()
        if st.button("⚠️ Limitations & Gaps", use_container_width=True, help="Examine author constraints and unexplored areas"):
            st.session_state.active_query_action = "gaps"
            st.rerun()
    with col_p3:
        if st.button("⚖️ Compare Papers", use_container_width=True, disabled=total_indexed_papers < 2, help="Synthesize methodological trade-offs across documents"):
            st.session_state.active_query_action = "compare"
            st.rerun()
        if st.button("📖 Literature Review", use_container_width=True, help="Formal academic synthesis with in-text citations"):
            st.session_state.active_query_action = "lit_review"
            st.rerun()

# Render existing conversation messages
for msg in messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🎓"):
            st.markdown(msg["content"])
            citations = msg.get("citations", [])
            if citations:
                with st.expander(f"📚 Verifiable Source Citations ({len(citations)})", expanded=False):
                    for idx, cit in enumerate(citations, start=1):
                        score_pct = f"{cit.get('similarity_score', 0) * 100:.1f}%"
                        title = cit.get("paper_title", "Unknown Paper")
                        page = cit.get("page_number", "?")
                        cit_num = cit.get("citation_id") or idx
                        st.markdown(
                            f"**[{cit_num}] {title}** — Page {page} &nbsp;`Relevance: {score_pct}`"
                        )
                        snippet = cit.get("snippet", "")
                        if snippet:
                            st.caption(f"_{snippet}_")

# -----------------------------------------------------------------------------
# 9. Query Execution & Research Action Dispatcher
# -----------------------------------------------------------------------------
chat_input_val = st.chat_input("Ask a question about your research papers, methodologies, or findings...")

# Determine effective query: either typed in input or triggered by research tool
active_action = st.session_state.active_query_action
query_to_process = None

if active_action:
    st.session_state.active_query_action = None
    if total_indexed_papers == 0:
        st.warning("⚠️ Please upload at least one research paper above to perform research analysis.")
    else:
        doc_ids = list(document_registry.keys())
        primary_doc_id = (
            st.session_state.selected_focus_doc_id
            if st.session_state.selected_focus_doc_id in document_registry
            else doc_ids[0]
        )
        primary_title = document_registry[primary_doc_id].get("paper_title", "Research Paper")

        if active_action == "summarize":
            query_to_process = f"Provide a comprehensive, structured academic summary of '{primary_title}' across all core research dimensions."
        elif active_action == "methodology":
            query_to_process = f"Explain the proposed methodology, architecture, and mathematical algorithms of '{primary_title}' in detail."
        elif active_action == "compare":
            query_to_process = "Compare the research objectives, proposed methodologies, datasets, algorithms, and empirical results across all uploaded research papers."
        elif active_action == "gaps":
            query_to_process = "Identify the primary author-acknowledged limitations, methodological constraints, and unexplored research gaps across the uploaded papers."
        elif active_action == "lit_review":
            query_to_process = "Synthesize an academic literature review covering the theoretical context, paper-wise contributions, comparative findings, and open research directions."
        elif active_action == "findings":
            query_to_process = "What are the major scientific findings, empirical benchmarks, and primary contributions established in this research?"
        elif active_action == "explain_simply":
            query_to_process = f"Explain the core concept and methodology of '{primary_title}' in clear, intuitive, beginner-friendly terms with real-world analogies."
        elif active_action == "quiz":
            query_to_process = "Generate a research comprehension quiz with multiple-choice questions, conceptual prompts, and verifiable answers based on the uploaded papers."

elif chat_input_val:
    query_to_process = chat_input_val

# Execute query if one is submitted or triggered
if query_to_process:
    if total_indexed_papers == 0:
        st.warning("⚠️ Please upload at least one research paper above before asking questions.")
    else:
        # 1. Save user message to database
        conv_store.add_message(
            conversation_id=conv_id,
            role="user",
            content=query_to_process,
        )

        # 2. Render user bubble immediately
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(query_to_process)

        # 3. Process query using appropriate backend service
        with st.chat_message("assistant", avatar="🎓"):
            with st.spinner("Analyzing research papers and retrieving verifiable context..."):
                try:
                    q_lower = query_to_process.lower()
                    doc_ids = list(document_registry.keys())
                    primary_doc_id = (
                        st.session_state.selected_focus_doc_id
                        if st.session_state.selected_focus_doc_id in document_registry
                        else doc_ids[0]
                    )

                    # Detect if the user named a specific paper in their prompt
                    target_doc_id = primary_doc_id
                    for d_id, d_info in document_registry.items():
                        title_words = [
                            w for w in d_info.get("paper_title", "").lower().replace(".pdf", "").replace("_", " ").replace("-", " ").split()
                            if len(w) >= 5
                        ]
                        if sum(1 for w in title_words if w in q_lower) >= 2:
                            target_doc_id = d_id
                            break

                    # Branch to specialized high-level engines if applicable
                    if ("compare" in q_lower or active_action == "compare") and len(doc_ids) >= 2:
                        comp_res = comparator.compare_papers(doc_ids)
                        answer_text = (
                            comp_res.get("markdown_report")
                            or comp_res.get("markdown_export")
                            or comp_res.get("raw_response", "")
                        )
                        citations = comp_res.get("citations", [])

                    elif ("compare" in q_lower or active_action == "compare") and len(doc_ids) < 2:
                        answer_text = (
                            "⚠️ **Multiple Papers Required for Comparison**\n\n"
                            "Comparing research papers requires at least two uploaded research papers in your library. "
                            "Please upload a second research paper above to automatically generate a multi-dimensional comparative matrix."
                        )
                        citations = []

                    elif "literature review" in q_lower or active_action == "lit_review":
                        lit_res = research_tools.generate_literature_review(doc_ids)
                        answer_text = lit_res.get("review_markdown", "")
                        citations = lit_res.get("citations", [])

                    elif "explain simply" in q_lower or active_action == "explain_simply":
                        meth_res = research_tools.explain_methodology(target_doc_id, beginner_friendly=True)
                        answer_text = meth_res.get("explanation_markdown", "")
                        citations = meth_res.get("citations", [])

                    elif "quiz" in q_lower or active_action == "quiz":
                        quiz_res = research_tools.generate_quiz(doc_ids=doc_ids)
                        answer_text = quiz_res.get("quiz_markdown", "")
                        citations = quiz_res.get("citations", [])

                    elif (
                        "structured summary" in q_lower
                        or active_action == "summarize"
                        or ("summarize" in q_lower and len(doc_ids) >= 1)
                    ):
                        target_title = document_registry[target_doc_id].get("paper_title", "Research Paper")
                        sum_res = summarizer.summarize_paper(target_doc_id, paper_title=target_title)
                        answer_text = f"### 🎯 Executive Summary — *{target_title}*\n{sum_res.get('overall_summary', '')}\n\n"
                        dims = sum_res.get("dimensions", {})
                        for k, cfg in CANONICAL_DIMENSIONS.items():
                            dim_title = cfg["title"]
                            dim_info = dims.get(dim_title) or dims.get(k) or {}
                            content = (
                                dim_info.get("content")
                                or dim_info.get("summary")
                                or "Not explicitly stated in the retrieved passages of this paper."
                            )
                            answer_text += f"#### 📌 {dim_title}\n{content}\n\n"
                        citations = sum_res.get("citations", [])

                    elif active_action == "methodology":
                        meth_res = research_tools.explain_methodology(target_doc_id, beginner_friendly=False)
                        answer_text = meth_res.get("explanation_markdown", "")
                        citations = meth_res.get("citations", [])

                    elif active_action == "gaps":
                        if len(doc_ids) >= 2:
                            gaps_res = insights_engine.generate_insights(doc_ids)
                            answer_text = gaps_res.get("markdown_report", "")
                            citations = gaps_res.get("citations", [])
                        else:
                            gaps_rag = rag_pipeline.answer_question(
                                query="What are the author-acknowledged limitations, methodological constraints, and future research directions or gaps?",
                                document_id=target_doc_id,
                            )
                            answer_text = gaps_rag.get("answer", "")
                            citations = gaps_rag.get("citations", [])

                    elif active_action == "findings":
                        rag_response = rag_pipeline.answer_question(
                            query="What are the primary scientific findings, empirical benchmark results, and novel contributions established in this research?",
                            filter_doc_ids=doc_ids if len(doc_ids) > 1 else None,
                            document_id=target_doc_id if len(doc_ids) == 1 else None,
                        )
                        answer_text = rag_response.get("answer", "")
                        citations = rag_response.get("citations", [])

                    else:
                        # Standard Conversational RAG with conversation memory
                        recent_msgs = conv_store.get_messages(conv_id)[-8:]
                        history_tuples = [(m["role"], m["content"]) for m in recent_msgs[:-1]]

                        rag_response = rag_pipeline.answer_question(
                            query=query_to_process,
                            conversation_history=history_tuples,
                            filter_doc_ids=doc_ids if len(doc_ids) > 1 else None,
                            document_id=target_doc_id if len(doc_ids) == 1 else None,
                        )
                        answer_text = rag_response.get("answer", "")
                        citations = rag_response.get("citations", [])

                    # 4. Save assistant response to conversation store
                    conv_store.add_message(
                        conversation_id=conv_id,
                        role="assistant",
                        content=answer_text,
                        citations=citations,
                    )
                    st.rerun()

                except APIKeyMissingError:
                    st.error("🔑 **API Key Missing**: Please configure your `GROQ_API_KEY` in your `.env` file.")
                except ModelNotFoundError as exc:
                    st.error(f"❌ **Model Unavailable**: {str(exc)}")
                except AuthenticationError as exc:
                    st.error(f"🔑 **Authentication Failure**: {str(exc)}")
                except RateLimitError as exc:
                    st.error(f"⏳ **Rate Limit Exceeded**: {str(exc)}")
                except LLMError as exc:
                    st.error(f"❌ **AI Generation Error**: {str(exc)}")
                except Exception as exc:
                    st.error(f"❌ **Analysis Error**: {str(exc)}")
