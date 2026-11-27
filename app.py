"""
ResearchMate AI: Your Personal AI-Powered Research Assistant.

A polished, conversational Generative AI platform for academic research analysis,
document question answering, structured summarization, comparative analysis,
and literature synthesis.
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
from src.llm_service import APIKeyMissingError, LLMError, LLMService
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
# 1. Page Configuration & Styling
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
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Sleek SaaS Chat Layout */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0b1120;
        border-right: 1px solid #1e293b;
    }
    
    /* Branding */
    .brand-title {
        font-size: 1.4rem;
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
    
    /* Action & Chat Buttons */
    .new-chat-btn {
        background: linear-gradient(135deg, #0284c7 0%, #2563eb 100%);
        color: white !important;
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        text-align: center;
        width: 100%;
        display: block;
        margin-bottom: 15px;
        text-decoration: none;
        border: none;
    }
    
    /* Prompt Suggestion Cards */
    .prompt-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        transition: all 0.2s ease-in-out;
        cursor: pointer;
    }
    .prompt-card:hover {
        border-color: #38bdf8;
        background-color: #243247;
        transform: translateY(-2px);
    }
    .prompt-card-title {
        font-weight: 600;
        color: #e2e8f0;
        font-size: 0.95rem;
        margin-bottom: 4px;
    }
    .prompt-card-desc {
        color: #94a3b8;
        font-size: 0.82rem;
    }
    
    /* Message Containers */
    .user-msg-box {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 14px 14px 2px 14px;
        padding: 14px 18px;
        margin-bottom: 12px;
        max-width: 85%;
        margin-left: auto;
        color: #f1f5f9;
        box-shadow: 0 2px 6px rgba(0,0,0,0.2);
    }
    
    .assistant-msg-box {
        background-color: #131c31;
        border: 1px solid #1e3a5f;
        border-left: 4px solid #38bdf8;
        border-radius: 14px 14px 14px 2px;
        padding: 18px 22px;
        margin-bottom: 16px;
        max-width: 95%;
        margin-right: auto;
        color: #e2e8f0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    
    /* Citation Badge */
    .citation-badge {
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
    
    /* Document item in sidebar */
    .doc-pill {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 10px 12px;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .doc-title {
        font-size: 0.85rem;
        font-weight: 500;
        color: #e2e8f0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        max-width: 170px;
    }
    
    .status-ready {
        color: #4ade80;
        font-size: 0.75rem;
        font-weight: 600;
    }
    
    /* Tool Navigation Pills */
    .tool-bar {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 8px 12px;
        margin-bottom: 20px;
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
    """Initialize and cache application backend services."""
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
# 3. Session State & Document Registry Management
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


if "conversation_id" not in st.session_state:
    recent_convs = conv_store.list_conversations()
    if recent_convs:
        st.session_state.conversation_id = recent_convs[0]["id"]
    else:
        st.session_state.conversation_id = conv_store.create_conversation(title="Research Chat")

if "active_tool" not in st.session_state:
    st.session_state.active_tool = "💬 Ask AI"

if "suggested_prompt" not in st.session_state:
    st.session_state.suggested_prompt = None

if "document_registry" not in st.session_state:
    st.session_state.document_registry = {}

# Single source of truth for indexed papers
document_registry = sync_document_registry()
total_indexed_papers = len(document_registry)

# -----------------------------------------------------------------------------
# 4. Left Sidebar (Branding, Chats, Papers, Insights, Settings)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand-title">🎓 ResearchMate AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-tagline">Your Personal AI-Powered Research Assistant</div>',
        unsafe_allow_html=True,
    )

    # + New Chat Button
    if st.button("➕ New Research Chat", use_container_width=True, type="primary"):
        new_id = conv_store.create_conversation(title="New Research Chat")
        st.session_state.conversation_id = new_id
        st.session_state.active_tool = "💬 Ask AI"
        st.session_state.suggested_prompt = None
        st.rerun()

    st.markdown("---")

    # Recent Conversations Section
    st.markdown("##### 💬 Recent Conversations")
    conversations = conv_store.list_conversations()

    if conversations:
        conv_titles = {c["id"]: c["title"] for c in conversations}
        current_idx = 0
        conv_id_list = list(conv_titles.keys())
        if st.session_state.conversation_id in conv_id_list:
            current_idx = conv_id_list.index(st.session_state.conversation_id)

        selected_conv_id = st.selectbox(
            "Select Chat Session",
            options=conv_id_list,
            format_func=lambda x: conv_titles.get(x, "Untitled Chat"),
            index=current_idx,
            label_visibility="collapsed",
        )

        if selected_conv_id != st.session_state.conversation_id:
            st.session_state.conversation_id = selected_conv_id
            st.rerun()

        # Rename & Delete Conversation controls in an expander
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
                st.session_state.conversation_id = rem[0]["id"] if rem else conv_store.create_conversation("New Chat")
                st.rerun()
    else:
        st.caption("No conversations yet.")

    st.markdown("---")

    # My Research Papers Section
    st.markdown(f"##### 📚 My Research Papers ({total_indexed_papers})")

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
                if st.button("✕", key=f"del_paper_{p_id}", help=f"Remove '{p_title}' from library"):
                    doc_manager.delete_paper(p_id)
                    st.session_state.document_registry.pop(p_id, None)
                    sync_document_registry()
                    st.toast(f"Removed '{p_title}' from research library.")
                    st.rerun()
    else:
        st.info("No research papers in library. Attach a PDF to begin!")

    st.markdown("---")

    # Saved Insights Section
    with st.expander("💡 Saved Research Insights", expanded=False):
        insights_list = conv_store.list_insights()
        if insights_list:
            for ins in insights_list:
                st.markdown(f"**{ins['title']}** ({ins['insight_type'].capitalize()})")
                st.caption(f"Saved: {ins['created_at'][:10]}")
                with st.popover("View"):
                    st.markdown(ins["content"])
                if st.button("Delete", key=f"del_ins_{ins['id']}"):
                    conv_store.delete_insight(ins["id"])
                    st.rerun()
                st.markdown("---")
        else:
            st.caption("No saved research insights yet. Generate a summary, comparison, or review to save insights.")

    st.markdown("---")

    # Settings & Grounding Info
    with st.expander("⚙️ System Status", expanded=False):
        provider_info = llm_service.get_provider_info()
        st.write(f"**AI Engine:** `{provider_info['provider'].upper()}`")
        st.write(f"**Model:** `{provider_info['model']}`")
        status_text = "🟢 Active" if provider_info["configured"] else "⚠️ API Key Missing"
        st.write(f"**Status:** {status_text}")
        st.caption("Deterministic academic mode active (temperature=0.0). Answers are strictly grounded in uploaded papers.")


# -----------------------------------------------------------------------------
# 5. Smart Tool Selection Navigation Bar
# -----------------------------------------------------------------------------
tools_list = [
    "💬 Ask AI",
    "📑 Summarize",
    "⚖️ Compare Papers",
    "🔍 Research Gaps",
    "📖 Literature Review",
    "🔬 Explain Methodology",
    "🎯 Research Quiz",
]

selected_tool = st.radio(
    "Research Tools",
    options=tools_list,
    index=tools_list.index(st.session_state.active_tool) if st.session_state.active_tool in tools_list else 0,
    horizontal=True,
    label_visibility="collapsed",
)
st.session_state.active_tool = selected_tool

st.markdown("---")

# -----------------------------------------------------------------------------
# 6. Automatic PDF Upload & Document Processing Flow
# -----------------------------------------------------------------------------
with st.expander("📎 Attach / Upload Research Papers (PDF)", expanded=(total_indexed_papers == 0)):
    uploaded_pdfs = st.file_uploader(
        "Drop research papers here to automatically analyze and index",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload digital PDF research papers. Files are validated, chunked, and indexed automatically in the background.",
    )

    if uploaded_pdfs:
        col_up1, col_up2 = st.columns([3, 1])
        with col_up1:
            st.info(f"📂 {len(uploaded_pdfs)} PDF file(s) selected. Click 'Process & Index Documents' to analyze and add to your library.")
        with col_up2:
            process_btn = st.button("⚡ Process & Index Documents", type="primary", use_container_width=True)

        if process_btn:
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            for uploaded_file in uploaded_pdfs:
                filename = uploaded_file.name
                file_bytes = uploaded_file.getvalue()

                def update_progress(msg: str, val: float):
                    status_text.markdown(f"**{filename}:** {msg}")
                    progress_bar.progress(val)

                try:
                    res = doc_manager.ingest_pdf(
                        filename=filename,
                        file_bytes=file_bytes,
                        progress_callback=update_progress,
                    )
                    st.session_state.document_registry[res["document_id"]] = res
                    st.success(f"✅ '{filename}' is ready! Indexed {res['total_chunks']} passages across {res['total_pages']} pages.")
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
            status_text.empty()
            sync_document_registry()
            st.rerun()

# -----------------------------------------------------------------------------
# 7. Tool Views Implementation
# -----------------------------------------------------------------------------

# -------------------------
# Tool 1: 💬 Ask AI (Chat)
# -------------------------
if selected_tool == "💬 Ask AI":
    conv_id = st.session_state.conversation_id
    messages = conv_store.get_messages(conv_id)

    # Empty State: Welcome banner & Suggested Prompts
    if not messages:
        st.markdown(
            """
            <div style="text-align: center; padding: 25px 15px 15px 15px;">
                <h1 style="color: #38bdf8; margin-bottom: 6px;">Welcome to ResearchMate AI</h1>
                <p style="color: #94a3b8; font-size: 1.05rem; max-width: 650px; margin: 0 auto;">
                    What would you like to explore today? Upload your research papers, ask natural-language questions, 
                    and synthesize insights with verifiable in-text page citations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### 💡 Suggested Research Inquiries")
        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            if st.button("📘 Explain in simple terms\n\nHigh-level conceptual breakdown for non-specialists", use_container_width=True):
                st.session_state.suggested_prompt = "Explain the core concept and objective of the uploaded paper in simple, beginner-friendly terms."
                st.rerun()
            if st.button("🔬 What methodology is used?\n\nExamine proposed frameworks and algorithms", use_container_width=True):
                st.session_state.suggested_prompt = "What is the primary methodology, architecture, or algorithm proposed in this research?"
                st.rerun()
        with col_p2:
            if st.button("📊 What are the main findings?\n\nKey experimental results and contributions", use_container_width=True):
                st.session_state.suggested_prompt = "What are the major experimental findings, contributions, and quantitative benchmarks achieved?"
                st.rerun()
            if st.button("⚠️ Identify limitations\n\nExamine author constraints and hardware bottlenecks", use_container_width=True):
                st.session_state.suggested_prompt = "What are the primary limitations, assumptions, and hardware or dataset constraints acknowledged by the authors?"
                st.rerun()
        with col_p3:
            if st.button("⚖️ Compare uploaded papers\n\nSynthesize methodological trade-offs across documents", use_container_width=True):
                st.session_state.suggested_prompt = "Compare the approaches, methodologies, and findings across all my uploaded research papers."
                st.rerun()
            if st.button("📖 Prepare literature review\n\nFormal academic synthesis with in-text citations", use_container_width=True):
                st.session_state.suggested_prompt = "Help me prepare an academic literature review summarizing the background, contributions, and research gaps."
                st.rerun()

    # Render Conversation Messages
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
                        for cit in citations:
                            score_pct = f"{cit.get('similarity_score', 0) * 100:.1f}%"
                            title = cit.get("paper_title", "Unknown Paper")
                            page = cit.get("page_number", "?")
                            st.markdown(f"**[{cit.get('citation_id', '•')}] {title} — Page {page}** `Relevance: {score_pct}`")
                            snippet = cit.get("snippet", "")
                            if snippet:
                                st.caption(f"_{snippet}_")

    # Chat Input Box
    chat_prompt = st.chat_input("Ask a question about your research papers, methodologies, or findings...")
    if st.session_state.suggested_prompt:
        chat_prompt = st.session_state.suggested_prompt
        st.session_state.suggested_prompt = None

    if chat_prompt:
        if total_indexed_papers == 0:
            st.warning("⚠️ Please upload at least one research paper above before asking questions.")
        else:
            # 1. Save user message to database
            conv_store.add_message(
                conversation_id=conv_id,
                role="user",
                content=chat_prompt,
            )

            # 2. Display user message immediately
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(chat_prompt)

            # 3. Retrieve context & generate grounded answer
            with st.chat_message("assistant", avatar="🎓"):
                with st.spinner("Analyzing research papers and retrieving verifiable context..."):
                    try:
                        # Build conversational history
                        recent_msgs = conv_store.get_messages(conv_id)[-6:]
                        history_tuples = [(m["role"], m["content"]) for m in recent_msgs[:-1]]

                        rag_response = rag_pipeline.answer_question(
                            query=chat_prompt,
                            conversation_history=history_tuples,
                        )

                        answer_text = rag_response.get("answer", "")
                        citations = rag_response.get("citations", [])

                        st.markdown(answer_text)

                        if citations:
                            with st.expander(f"📚 Verifiable Source Citations ({len(citations)})", expanded=False):
                                for cit in citations:
                                    score_pct = f"{cit.get('similarity_score', 0) * 100:.1f}%"
                                    title = cit.get("paper_title", "Unknown Paper")
                                    page = cit.get("page_number", "?")
                                    st.markdown(f"**[{cit.get('citation_id', '•')}] {title} — Page {page}** `Relevance: {score_pct}`")
                                    snippet = cit.get("snippet", "")
                                    if snippet:
                                        st.caption(f"_{snippet}_")

                        # 4. Save assistant response to database
                        conv_store.add_message(
                            conversation_id=conv_id,
                            role="assistant",
                            content=answer_text,
                            citations=citations,
                        )

                    except APIKeyMissingError:
                        st.error("🔑 API Key Missing: Please configure your LLM API key in the `.env` file.")
                    except LLMError as exc:
                        st.error(f"❌ AI Generation Error: {str(exc)}")
                    except Exception as exc:
                        st.error(f"❌ Retrieval Error: {str(exc)}")

# -----------------------------------
# Tool 2: 📑 Smart Paper Summarization
# -----------------------------------
elif selected_tool == "📑 Summarize":
    st.subheader("📑 Structured Research Paper Summarization")
    st.markdown(
        "Synthesize any indexed research paper across **8 canonical scientific dimensions** "
        "with strictly grounded facts and page-level citations."
    )

    if total_indexed_papers == 0:
        st.info("Please upload a research paper to generate structured summaries.")
    else:
        doc_options = {p_id: doc.get("paper_title", p_id) for p_id, doc in document_registry.items()}
        selected_doc_id = st.selectbox(
            "Select Paper to Summarize",
            options=list(doc_options.keys()),
            format_func=lambda x: doc_options.get(x, x),
        )

        if st.button("Generate Structured Summary", type="primary"):
            with st.spinner("Extracting multi-dimensional scientific summary..."):
                try:
                    summary_result = summarizer.summarize_paper(
                        document_id=selected_doc_id,
                        paper_title=doc_options.get(selected_doc_id),
                    )
                    paper_title = summary_result.get("paper_title", doc_options.get(selected_doc_id, "Research Paper"))

                    # Display Overall Executive Summary
                    st.markdown("### 🎯 Executive Summary")
                    st.markdown(summary_result.get("overall_summary", "No overall summary available."))

                    # Display 8 Canonical Dimensions
                    st.markdown("### 🔬 In-Depth Dimensional Analysis")
                    dimensions = summary_result.get("dimensions", {})
                    for dim_key, dim_title in DIMENSION_TITLES.items():
                        dim_data = dimensions.get(dim_key, {})
                        with st.expander(f"📌 {dim_title}", expanded=(dim_key == "methodology")):
                            st.markdown(dim_data.get("summary", "Not explicitly stated in the paper."))
                            cits = dim_data.get("citations", [])
                            if cits:
                                st.markdown("**Source Passages:**")
                                for c in cits:
                                    st.caption(f"• Page {c.get('page_number', '?')} (Relevance: {c.get('similarity_score', 0)*100:.1f}%)")

                    # Save and Export Controls
                    st.markdown("---")
                    col_s1, col_s2 = st.columns(2)
                    with col_s1:
                        if st.button("💾 Save to Insights", key="save_sum_ins"):
                            full_text = f"# Executive Summary\n{summary_result.get('overall_summary', '')}\n\n"
                            for k, t in DIMENSION_TITLES.items():
                                full_text += f"## {t}\n{dimensions.get(k, {}).get('summary', '')}\n\n"
                            conv_store.save_insight(
                                title=f"Summary: {paper_title}",
                                insight_type="summary",
                                content=full_text,
                                doc_ids=[selected_doc_id],
                            )
                            st.success("Summary saved to your Research Insights!")
                    with col_s2:
                        report_md = research_tools.format_export_report(
                            title=f"Structured Summary: {paper_title}",
                            content=summary_result.get("overall_summary", ""),
                            report_type="Paper Summary",
                        )
                        st.download_button(
                            "📥 Download Markdown Report",
                            data=report_md,
                            file_name=f"Summary_{paper_title}.md",
                            mime="text/markdown",
                        )

                except Exception as exc:
                    st.error(f"Summarization error: {str(exc)}")

# -----------------------------------
# Tool 3: ⚖️ Multi-Paper Comparison
# -----------------------------------
elif selected_tool == "⚖️ Compare Papers":
    st.subheader("⚖️ Multi-Paper Comparative Matrix")
    st.markdown(
        "Contrast architectures, algorithms, datasets, metrics, limitations, and future directions "
        "side-by-side across multiple research papers."
    )

    if total_indexed_papers < 2:
        st.warning(f"⚠️ Comparison requires at least 2 indexed research papers. Currently available: {total_indexed_papers}. Please upload additional papers.")
    else:
        doc_options = {p_id: doc.get("paper_title", p_id) for p_id, doc in document_registry.items()}
        selected_docs = st.multiselect(
            "Select Papers to Compare (minimum 2)",
            options=list(doc_options.keys()),
            default=list(doc_options.keys())[:min(3, len(doc_options))],
            format_func=lambda x: doc_options.get(x, x),
        )

        if len(selected_docs) >= 2:
            if st.button("Generate Comparative Matrix", type="primary"):
                with st.spinner("Analyzing comparative dimensions and contrasting methodologies..."):
                    try:
                        comp_result = comparator.compare_papers(selected_docs)

                        # Display Side-by-Side Matrix
                        st.markdown("### 📊 Side-by-Side Dimensional Comparison")
                        matrix_df = comparator.build_comparison_dataframe(comp_result)
                        st.dataframe(matrix_df, use_container_width=True)

                        # Gap Analysis
                        gap_analysis = comp_result.get("gap_analysis", "")
                        if gap_analysis:
                            st.markdown("### 🔍 Collective Research Gaps & Trade-offs")
                            st.markdown(gap_analysis)

                        # Save and Export
                        st.markdown("---")
                        col_c1, col_c2 = st.columns(2)
                        with col_c1:
                            if st.button("💾 Save Comparison to Insights"):
                                md_export = comp_result.get("markdown_export", "")
                                conv_store.save_insight(
                                    title=f"Comparison: {len(selected_docs)} Papers",
                                    insight_type="comparison",
                                    content=md_export,
                                    doc_ids=selected_docs,
                                )
                                st.success("Comparison saved to Insights!")
                        with col_c2:
                            st.download_button(
                                "📥 Download Comparison Matrix (Markdown)",
                                data=comp_result.get("markdown_export", ""),
                                file_name="Multi_Paper_Comparison.md",
                                mime="text/markdown",
                            )

                    except Exception as exc:
                        st.error(f"Comparison error: {str(exc)}")
        else:
            st.info("Select at least 2 papers from the list above to enable comparison.")

# -----------------------------------
# Tool 4: 🔍 Research Gap Finder
# -----------------------------------
elif selected_tool == "🔍 Research Gaps":
    st.subheader("🔍 Research Gap & Limitations Finder")
    st.markdown(
        "Uncover explicitly acknowledged author limitations, recurring challenges across the literature, "
        "and AI-inferred unexplored opportunities."
    )

    if total_indexed_papers == 0:
        st.info("Upload research papers to identify research gaps.")
    else:
        doc_options = {p_id: doc.get("paper_title", p_id) for p_id, doc in document_registry.items()}
        selected_doc_ids = st.multiselect(
            "Select Papers for Gap Analysis",
            options=list(doc_options.keys()),
            default=list(doc_options.keys()),
            format_func=lambda x: doc_options.get(x, x),
        )

        if selected_doc_ids:
            if st.button("Discover Research Gaps", type="primary"):
                with st.spinner("Extracting limitations, constraints, and research opportunities..."):
                    try:
                        insights = insights_engine.generate_insights(selected_doc_ids)

                        # Author-Stated Limitations vs AI-Inferred Opportunities
                        st.markdown("### ⚠️ Author-Acknowledged Limitations & Boundaries")
                        st.markdown(insights.get("common_limitations", "No common limitations extracted."))

                        st.markdown("### 💡 High-Potential Research Gaps & Next Frontiers")
                        st.markdown(insights.get("future_opportunities", "No future opportunities extracted."))

                        st.markdown("### 🔄 Recurring Problems & Approaches")
                        st.markdown(insights.get("recurring_problems", "No recurring problems identified."))

                        # Save to Insights
                        if st.button("💾 Save Gaps Analysis"):
                            combined_text = f"## Limitations\n{insights.get('common_limitations','')}\n\n## Opportunities\n{insights.get('future_opportunities','')}"
                            conv_store.save_insight(
                                title=f"Research Gaps: {len(selected_doc_ids)} Papers",
                                insight_type="gaps",
                                content=combined_text,
                                doc_ids=selected_doc_ids,
                            )
                            st.success("Research gaps saved to Insights!")

                    except Exception as exc:
                        st.error(f"Gap analysis error: {str(exc)}")

# -----------------------------------
# Tool 5: 📖 Literature Review Generator
# -----------------------------------
elif selected_tool == "📖 Literature Review":
    st.subheader("📖 Formal Academic Literature Review Generator")
    st.markdown(
        "Synthesize a publication-grade literature review across your uploaded research papers, "
        "structured into 8 academic sections with verifiable in-text page citations."
    )

    if total_indexed_papers == 0:
        st.info("Upload research papers to generate literature reviews.")
    else:
        doc_options = {p_id: doc.get("paper_title", p_id) for p_id, doc in document_registry.items()}
        review_doc_ids = st.multiselect(
            "Select Papers for Literature Review",
            options=list(doc_options.keys()),
            default=list(doc_options.keys()),
            format_func=lambda x: doc_options.get(x, x),
        )

        topic_focus = st.text_input(
            "Optional Focus Area or Sub-topic",
            placeholder="e.g. Attention mechanisms, efficiency benchmarks, zero-shot generalization...",
        )

        if review_doc_ids:
            if st.button("Synthesize Literature Review", type="primary"):
                with st.spinner("Synthesizing comprehensive academic literature review..."):
                    try:
                        review_result = research_tools.generate_literature_review(
                            doc_ids=review_doc_ids,
                            topic_focus=topic_focus.strip() or None,
                        )

                        review_md = review_result.get("review_markdown", "")
                        st.markdown(review_md)

                        citations = review_result.get("citations", [])
                        if citations:
                            with st.expander(f"📚 Cited Sources ({len(citations)})", expanded=False):
                                for c in citations:
                                    st.caption(f"• **{c.get('paper_title')}** — Page {c.get('page_number')} (Relevance: {c.get('similarity_score',0)*100:.1f}%)")

                        # Save and Export Controls
                        st.markdown("---")
                        col_l1, col_l2 = st.columns(2)
                        with col_l1:
                            if st.button("💾 Save Literature Review"):
                                conv_store.save_insight(
                                    title=f"Lit Review ({len(review_doc_ids)} Papers)",
                                    insight_type="lit_review",
                                    content=review_md,
                                    doc_ids=review_doc_ids,
                                )
                                st.success("Literature Review saved to Insights!")
                        with col_l2:
                            report_file = research_tools.format_export_report(
                                title="Academic Literature Review",
                                content=review_md,
                                report_type="Literature Review",
                                citations=citations,
                            )
                            st.download_button(
                                "📥 Download Literature Review (Markdown)",
                                data=report_file,
                                file_name="Academic_Literature_Review.md",
                                mime="text/markdown",
                            )

                    except Exception as exc:
                        st.error(f"Literature review generation failed: {str(exc)}")

# -----------------------------------
# Tool 6: 🔬 Methodology Explainer
# -----------------------------------
elif selected_tool == "🔬 Explain Methodology":
    st.subheader("🔬 Methodology & Framework Explainer")
    st.markdown(
        "Demystify complex models, mathematical algorithms, training pipelines, and architectures "
        "with step-by-step technical breakdowns."
    )

    if total_indexed_papers == 0:
        st.info("Upload research papers to explore methodologies.")
    else:
        doc_options = {p_id: doc.get("paper_title", p_id) for p_id, doc in document_registry.items()}
        target_doc_id = st.selectbox(
            "Select Paper to Analyze",
            options=list(doc_options.keys()),
            format_func=lambda x: doc_options.get(x, x),
        )

        beginner_toggle = st.checkbox(
            "Explain in beginner-friendly language (intuitive analogies & plain explanations)",
            value=False,
        )

        if st.button("Break Down Methodology", type="primary"):
            with st.spinner("Analyzing technical architectures and mathematical stages..."):
                try:
                    explanation_res = research_tools.explain_methodology(
                        doc_id=target_doc_id,
                        beginner_friendly=beginner_toggle,
                    )

                    expl_md = explanation_res.get("explanation_markdown", "")
                    st.markdown(expl_md)

                    # Export / Save
                    col_m1, col_m2 = st.columns(2)
                    with col_m1:
                        if st.button("💾 Save Methodology Breakdown"):
                            conv_store.save_insight(
                                title=f"Methodology: {doc_options.get(target_doc_id)}",
                                insight_type="methodology",
                                content=expl_md,
                                doc_ids=[target_doc_id],
                            )
                            st.success("Methodology explanation saved!")
                    with col_m2:
                        report_text = research_tools.format_export_report(
                            title=f"Methodology Breakdown: {doc_options.get(target_doc_id)}",
                            content=expl_md,
                            report_type="Methodology Analysis",
                        )
                        st.download_button(
                            "📥 Download Report (Markdown)",
                            data=report_text,
                            file_name="Methodology_Breakdown.md",
                            mime="text/markdown",
                        )

                except Exception as exc:
                    st.error(f"Methodology explanation error: {str(exc)}")

# -----------------------------------
# Tool 7: 🎯 Research Quiz Generator
# -----------------------------------
elif selected_tool == "🎯 Research Quiz":
    st.subheader("🎯 Research Comprehension Quiz")
    st.markdown(
        "Test your understanding of the research papers with automatically generated "
        "multiple-choice questions, conceptual prompts, and detailed verifiable explanations."
    )

    if total_indexed_papers == 0:
        st.info("Upload research papers to generate comprehension quizzes.")
    else:
        doc_options = {"all": "All Uploaded Research Papers"}
        doc_options.update({p_id: doc.get("paper_title", p_id) for p_id, doc in document_registry.items()})

        quiz_target = st.selectbox(
            "Select Target Paper(s)",
            options=list(doc_options.keys()),
            format_func=lambda x: doc_options.get(x, x),
        )

        num_q = st.slider("Number of Questions", min_value=3, max_value=8, value=5)

        if st.button("Generate Research Quiz", type="primary"):
            with st.spinner("Formulating comprehension questions and answer keys..."):
                try:
                    target_id = None if quiz_target == "all" else quiz_target
                    quiz_res = research_tools.generate_quiz(
                        doc_id=target_id,
                        num_questions=num_q,
                    )

                    st.markdown(quiz_res.get("quiz_markdown", ""))

                    # Save Quiz
                    if st.button("💾 Save Quiz to Insights"):
                        conv_store.save_insight(
                            title=f"Quiz: {doc_options.get(quiz_target)}",
                            insight_type="quiz",
                            content=quiz_res.get("quiz_markdown", ""),
                            doc_ids=[quiz_target] if quiz_target != "all" else None,
                        )
                        st.success("Quiz saved to Insights!")

                except Exception as exc:
                    st.error(f"Quiz generation error: {str(exc)}")

