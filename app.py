"""
ResearchMate AI: Your Personal AI-Powered Research Assistant.

ChatGPT-style conversational interface featuring:
- Conversation-focused collapsible left sidebar (New Chat, selectable history, delete)
- Single compact horizontal row of 6 research actions at the top
- Independent chronological AI responses per action (never overwriting prior results)
- Integrated PDF upload inside the fixed bottom chat input (with compact removable chips)
- Per-conversation document isolation and persistent SQLite + ChromaDB storage
"""

from typing import Any, Dict, List
import streamlit as st

from src.comparator import PaperComparator
from src.conversation_store import ConversationStore
from src.document_manager import DocumentManager, ScannedPDFError
from src.insights import ResearchInsightsEngine
from src.llm_service import (
    APIKeyMissingError,
    AuthenticationError,
    LLMError,
    ModelNotFoundError,
    RateLimitError,
)
from src.pdf_processor import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    InvalidPDFError,
)
from src.rag_pipeline import RAGPipeline
from src.research_tools import ResearchToolsEngine
from src.summarizer import CANONICAL_DIMENSIONS, PaperSummarizer
from utils.helpers import generate_doc_id

# -----------------------------------------------------------------------------
# 1. Page Configuration & Restrained Academic SaaS Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="ResearchMate AI — Academic Research Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    /* Hide default Streamlit colored header bar & trim excess top padding */
    [data-testid="stDecoration"] {
        display: none;
    }
    .stMainBlockContainer {
        padding-top: 3.85rem !important;
        padding-bottom: 1rem !important;
        max-width: 960px;
    }

    /* Compact Sidebar Styling */
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.18);
    }
    section[data-testid="stSidebar"] .stVerticalBlock {
        gap: 0.45rem;
    }
    section[data-testid="stSidebar"] div[class*="st-key-conv_del_"] button {
        padding: 0.25rem 0.25rem !important;
        min-width: 30px !important;
        display: flex !important;
        justify-content: center !important;
    }
    .brand-header {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        padding: 4px 0 2px 0;
    }
    .brand-sub {
        font-size: 0.78rem;
        opacity: 0.7;
        margin-bottom: 10px;
    }
    .sidebar-section-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.6;
        margin: 10px 0 4px 0;
    }

    /* Top Single-Row Research Action Toolbar */
    .st-key-action_toolbar {
        border-bottom: 1px solid rgba(128, 128, 128, 0.16);
        padding-top: 2px;
        padding-bottom: 10px;
        margin-bottom: 8px;
        overflow-x: auto !important;
        scrollbar-width: thin;
        position: relative;
        z-index: 2;
    }
    .st-key-action_toolbar button {
        border-radius: 999px !important;
        padding: 0.28rem 0.65rem !important;
        min-height: 34px !important;
        font-size: 0.81rem !important;
        font-weight: 500 !important;
        white-space: nowrap !important;
    }

    /* Responsive Independent Scrolling Chat Feed */
    .st-key-chat_scroll_feed {
        max-height: calc(100vh - 235px) !important;
        padding-right: 6px;
    }

    /* Minimal Welcome State */
    .welcome-wrap {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        min-height: 50vh;
        padding: 24px 16px;
    }
    .welcome-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 6px;
    }
    .welcome-subtitle {
        font-size: 1.02rem;
        font-weight: 500;
        opacity: 0.82;
        margin-bottom: 10px;
    }
    .welcome-desc {
        font-size: 0.92rem;
        opacity: 0.65;
        max-width: 520px;
        line-height: 1.5;
    }

    /* Compact Attachment Chips in Bottom Container */
    .st-key-attachment_strip {
        padding-bottom: 4px;
    }
    .st-key-attachment_strip button {
        border-radius: 999px !important;
        padding: 2px 10px !important;
        min-height: 26px !important;
        font-size: 0.78rem !important;
        line-height: 1.2 !important;
    }
    .chip-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: var(--secondary-background-color, #f3f4f6);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 999px;
        padding: 3px 10px;
        font-size: 0.78rem;
        max-width: 260px;
    }
    .chip-name {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        font-weight: 500;
    }
    .chip-status {
        color: #16a34a;
        font-weight: 600;
        font-size: 0.72rem;
        flex-shrink: 0;
    }

    /* Clean Conversation Buttons in Sidebar */
    section[data-testid="stSidebar"] button p {
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 2. Cached Backend Services Initialization (Existing Working Engines)
# -----------------------------------------------------------------------------
@st.cache_resource
def get_services() -> Dict[str, Any]:
    """Initialize and cache core ResearchMate AI backend services."""
    return {
        "conv_store": ConversationStore(),
        "doc_manager": DocumentManager(),
        "rag_pipeline": RAGPipeline(),
        "summarizer": PaperSummarizer(),
        "comparator": PaperComparator(),
        "insights_engine": ResearchInsightsEngine(),
        "research_tools": ResearchToolsEngine(),
    }


services = get_services()
conv_store: ConversationStore = services["conv_store"]
doc_manager: DocumentManager = services["doc_manager"]
rag_pipeline: RAGPipeline = services["rag_pipeline"]
summarizer: PaperSummarizer = services["summarizer"]
comparator: PaperComparator = services["comparator"]
insights_engine: ResearchInsightsEngine = services["insights_engine"]
research_tools: ResearchToolsEngine = services["research_tools"]


def _migrate_legacy_attachments_once() -> None:
    """
    One-time non-destructive migration: if upgrading from a version without
    per-conversation attachments, attach existing ChromaDB papers to legacy
    non-empty conversations so existing user history continues working.
    New conversations always begin with 0 papers.
    """
    if conv_store.has_any_document_attachments():
        return
    try:
        existing_convs = conv_store.list_conversations()
        indexed_papers = doc_manager.get_indexed_papers()
    except Exception:
        return

    if not existing_convs or not indexed_papers:
        return

    for c in existing_convs:
        if conv_store.get_messages(c["id"]):
            for p in indexed_papers:
                conv_store.attach_document(
                    conversation_id=c["id"],
                    document_id=p["document_id"],
                    paper_title=p.get("paper_title", "Untitled Paper"),
                    chunk_count=p.get("chunk_count", 0),
                )


_migrate_legacy_attachments_once()

# -----------------------------------------------------------------------------
# 3. Session State Setup
# -----------------------------------------------------------------------------
if "conversation_id" not in st.session_state:
    existing = conv_store.list_conversations()
    if existing:
        st.session_state.conversation_id = existing[0]["id"]
    else:
        st.session_state.conversation_id = conv_store.create_conversation(title="New Research Chat")

if "pending_action" not in st.session_state:
    st.session_state.pending_action = None

# Ensure active conversation exists in SQLite
if not conv_store.get_conversation(st.session_state.conversation_id):
    remaining = conv_store.list_conversations()
    st.session_state.conversation_id = (
        remaining[0]["id"]
        if remaining
        else conv_store.create_conversation(title="New Research Chat")
    )

conv_id: str = st.session_state.conversation_id

# -----------------------------------------------------------------------------
# 4. Left Sidebar (ChatGPT-Style Conversations Only — No Papers Section)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand-header">🎓 ResearchMate AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">AI Academic Research Assistant</div>', unsafe_allow_html=True)

    if st.button("＋ New Chat", key="btn_new_chat", use_container_width=True, type="primary"):
        new_conv_id = conv_store.create_conversation(title="New Research Chat")
        st.session_state.conversation_id = new_conv_id
        st.session_state.pending_action = None
        st.rerun()

    st.markdown('<div class="sidebar-section-label">Conversations</div>', unsafe_allow_html=True)

    conversations = conv_store.list_conversations()
    for conv in conversations[:20]:
        c_id = conv["id"]
        c_title = conv["title"] or "New Research Chat"
        is_active = c_id == conv_id
        short_title = c_title if len(c_title) <= 26 else c_title[:24] + "…"

        col_title, col_del = st.columns([4.4, 1.1], gap="small")
        with col_title:
            if st.button(
                short_title,
                key=f"conv_select_{c_id}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
                help=c_title,
            ):
                if not is_active:
                    st.session_state.conversation_id = c_id
                    st.session_state.pending_action = None
                    st.rerun()
        with col_del:
            if st.button("✕", key=f"conv_del_{c_id}", help="Delete conversation", use_container_width=True):
                # Clean up any papers orphaned when deleting this conversation
                attached = conv_store.get_conversation_documents(c_id)
                conv_store.delete_conversation(c_id)
                for doc in attached:
                    d_id = doc["document_id"]
                    if not conv_store.is_document_attached_anywhere(d_id):
                        try:
                            doc_manager.delete_paper(d_id)
                        except Exception:
                            pass
                if c_id == conv_id:
                    rem = conv_store.list_conversations()
                    st.session_state.conversation_id = (
                        rem[0]["id"]
                        if rem
                        else conv_store.create_conversation(title="New Research Chat")
                    )
                    st.session_state.pending_action = None
                st.rerun()

# Refresh active conversation's documents & messages
conv_docs = conv_store.get_conversation_documents(conv_id)
conv_doc_ids: List[str] = [d["document_id"] for d in conv_docs]
conv_doc_titles: Dict[str, str] = {d["document_id"]: d["paper_title"] for d in conv_docs}
messages = conv_store.get_messages(conv_id)

# -----------------------------------------------------------------------------
# 5. Top Single-Row Research Action Toolbar (Only 6 Buttons, Displayed Once)
# -----------------------------------------------------------------------------
ACTION_BUTTONS = [
    ("summarize", "Summarize", "Generate structured academic summary of attached paper(s)"),
    ("compare", "Compare", "Compare uploaded papers across key academic dimensions"),
    ("lit_review", "Literature Review", "Synthesize a connected academic literature review"),
    ("gaps", "Research Gaps", "Identify explicitly stated and inferred research gaps"),
    ("methodology", "Methodology", "Analyze methodologies, models, algorithms, datasets, and setup"),
    ("findings", "Key Findings", "Extract major findings and scientific contributions"),
]

with st.container(horizontal=True, wrap=False, gap="small", key="action_toolbar"):
    for act_key, act_label, act_help in ACTION_BUTTONS:
        if st.button(act_label, key=f"act_{act_key}", help=act_help):
            st.session_state.pending_action = act_key

# -----------------------------------------------------------------------------
# 6. Helper Functions for Independent Action Execution & File Ingestion
# -----------------------------------------------------------------------------
def _format_summary_markdown(title: str, sum_res: Dict[str, Any]) -> str:
    """Render structured summary output for a single paper."""
    parts = [f"### Structured Summary: *{title}*\n"]
    overall = sum_res.get("overall_summary", "").strip()
    if overall:
        parts.append(f"#### Executive Summary\n{overall}\n")
    dims = sum_res.get("dimensions", {})
    for k, cfg in CANONICAL_DIMENSIONS.items():
        dim_title = cfg["title"]
        dim_info = dims.get(dim_title) or dims.get(k) or {}
        content = (
            dim_info.get("content")
            or dim_info.get("summary")
            or "Not explicitly stated in the retrieved passages of this paper."
        )
        parts.append(f"#### {dim_title}\n{content}\n")
    return "\n".join(parts)


def _ingest_uploaded_files(files: List[Any], target_conv_id: str) -> List[str]:
    """
    Automatically process newly attached PDFs (reusing already-indexed ChromaDB records
    for identical files) and attach them strictly to the target conversation.
    """
    added_names: List[str] = []
    status_placeholder = st.empty()
    progress_bar = st.progress(0.0)

    for idx, f in enumerate(files):
        filename = f.name
        file_bytes = f.getvalue()
        candidate_doc_id = generate_doc_id(filename, file_bytes)

        # Fast-path: if exact same PDF is already indexed in ChromaDB, attach without duplicating
        try:
            existing_chunks = doc_manager.vector_store.get_document_chunks(candidate_doc_id)
        except Exception:
            existing_chunks = []

        if existing_chunks:
            conv_store.attach_document(
                conversation_id=target_conv_id,
                document_id=candidate_doc_id,
                paper_title=filename,
                chunk_count=len(existing_chunks),
            )
            added_names.append(filename)
            progress_bar.progress((idx + 1) / len(files))
            continue

        def on_progress(msg: str, val: float):
            friendly = "Processing PDF..."
            low = msg.lower()
            if "reading" in low or "extract" in low or "processing" in low:
                friendly = "Reading research paper..."
            elif "preparing" in low or "chunk" in low or "embed" in low or "vector" in low:
                friendly = "Indexing for semantic search..."
            elif "ready" in low:
                friendly = "Ready"
            status_placeholder.info(f"⏳ **{filename}:** {friendly}")
            progress_bar.progress(min(1.0, max(0.0, val)))

        try:
            res = doc_manager.ingest_pdf(
                filename=filename,
                file_bytes=file_bytes,
                progress_callback=on_progress,
            )
            conv_store.attach_document(
                conversation_id=target_conv_id,
                document_id=res["document_id"],
                paper_title=res.get("paper_title", filename),
                chunk_count=res.get("total_chunks", 0),
            )
            added_names.append(filename)
        except ScannedPDFError as exc:
            st.warning(f"⚠️ {exc}")
        except EncryptedPDFError as exc:
            st.error(f"🔒 {exc}")
        except (InvalidPDFError, CorruptedPDFError, EmptyPDFError) as exc:
            st.error(f"❌ {exc}")
        except Exception as exc:
            st.error(f"❌ Unable to process '{filename}': {exc}")

    progress_bar.empty()
    status_placeholder.empty()
    return added_names


def _render_citations(citations: List[Dict[str, Any]]) -> None:
    """Render collapsible source citations cleanly with 1-based numbering."""
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", expanded=False):
        for idx, cit in enumerate(citations, start=1):
            cit_num = cit.get("citation_id") or idx
            title = cit.get("paper_title", "Unknown Paper")
            page = cit.get("page_number", "?")
            score_pct = f"{cit.get('similarity_score', 0) * 100:.1f}%"
            st.markdown(f"**[{cit_num}] {title}** — Page {page} · `Relevance: {score_pct}`")
            snippet = cit.get("snippet", "")
            if snippet:
                st.caption(f"_{snippet}_")


def _execute_research_action(action_key: str, doc_ids: List[str], doc_titles: Dict[str, str]) -> None:
    """Execute one selected research action and append an independent entry to the conversation."""
    action_labels = {
        "summarize": "Action: Summarize",
        "compare": "Action: Compare",
        "lit_review": "Action: Literature Review",
        "gaps": "Action: Research Gaps",
        "methodology": "Action: Methodology",
        "findings": "Action: Key Findings",
    }
    user_entry = action_labels.get(action_key, f"Action: {action_key}")

    if not doc_ids:
        conv_store.add_message(conv_id, "user", user_entry)
        conv_store.add_message(
            conv_id,
            "assistant",
            "Please attach at least one PDF research paper using the **+** button in the chat input below before running this action.",
        )
        st.rerun()

    conv_store.add_message(conv_id, "user", user_entry)

    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_entry)

    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Analyzing uploaded research paper(s)..."):
            try:
                answer_text = ""
                citations: List[Dict[str, Any]] = []

                if action_key == "summarize":
                    summaries_md = []
                    seen_cits: Dict[tuple, Dict[str, Any]] = {}
                    for d_id in doc_ids:
                        p_title = doc_titles.get(d_id, "Research Paper")
                        res = summarizer.summarize_paper(d_id, paper_title=p_title)
                        summaries_md.append(_format_summary_markdown(p_title, res))
                        for c in res.get("citations", []):
                            ckey = (c.get("paper_title"), c.get("page_number"))
                            if ckey not in seen_cits:
                                seen_cits[ckey] = c
                    answer_text = "\n\n---\n\n".join(summaries_md)
                    citations = list(seen_cits.values())

                elif action_key == "compare":
                    if len(doc_ids) < 2:
                        answer_text = (
                            "Comparative analysis requires at least **two** research papers in this conversation. "
                            "Please attach another PDF using the **+** button inside the chat input below."
                        )
                    else:
                        comp_res = comparator.compare_papers(doc_ids, paper_titles=doc_titles)
                        answer_text = (
                            comp_res.get("markdown_report")
                            or comp_res.get("markdown_export")
                            or comp_res.get("raw_response", "")
                        )
                        citations = comp_res.get("citations", [])

                elif action_key == "lit_review":
                    lit_res = research_tools.generate_literature_review(doc_ids)
                    answer_text = lit_res.get("review_markdown", "")
                    citations = lit_res.get("citations", [])

                elif action_key == "gaps":
                    if len(doc_ids) >= 2:
                        gaps_res = insights_engine.generate_insights(doc_ids, paper_titles=doc_titles)
                        answer_text = gaps_res.get("markdown_report", "")
                        citations = gaps_res.get("citations", [])
                    else:
                        gap_query = (
                            "Identify the research gaps supported by this paper. "
                            "Organize the response strictly into two clear sections: "
                            "(1) Explicitly Stated Limitations & Future Directions (with exact [Paper Title, Page N] citations), and "
                            "(2) Inferred Research Gaps derived from the methodology, scope, and constraints."
                        )
                        gap_res = rag_pipeline.answer_question(
                            query=gap_query,
                            document_id=doc_ids[0],
                        )
                        answer_text = gap_res.get("answer", "")
                        citations = gap_res.get("citations", [])

                elif action_key == "methodology":
                    meth_sections = []
                    seen_cits: Dict[tuple, Dict[str, Any]] = {}
                    for d_id in doc_ids:
                        p_title = doc_titles.get(d_id, "Research Paper")
                        meth_res = research_tools.explain_methodology(d_id, beginner_friendly=False)
                        header = f"### Methodology Analysis: *{p_title}*\n\n" if len(doc_ids) > 1 else ""
                        meth_sections.append(header + meth_res.get("explanation_markdown", ""))
                        for c in meth_res.get("citations", []):
                            ckey = (c.get("paper_title"), c.get("page_number"))
                            if ckey not in seen_cits:
                                seen_cits[ckey] = c
                    answer_text = "\n\n---\n\n".join(meth_sections)
                    citations = list(seen_cits.values())

                elif action_key == "findings":
                    find_res = rag_pipeline.answer_question(
                        query=(
                            "Extract and synthesize the major scientific findings, empirical results, "
                            "performance metrics, and primary contributions established in the uploaded paper(s)."
                        ),
                        filter_doc_ids=doc_ids if len(doc_ids) > 1 else None,
                        document_id=doc_ids[0] if len(doc_ids) == 1 else None,
                    )
                    answer_text = find_res.get("answer", "")
                    citations = find_res.get("citations", [])

                conv_store.add_message(
                    conversation_id=conv_id,
                    role="assistant",
                    content=answer_text,
                    citations=citations,
                )
                st.rerun()

            except APIKeyMissingError:
                st.error("🔑 API key missing. Please configure `GROQ_API_KEY` in your `.env` file.")
            except ModelNotFoundError as exc:
                st.error(f"❌ Model unavailable: {exc}")
            except AuthenticationError as exc:
                st.error(f"🔑 Authentication failed: {exc}")
            except RateLimitError as exc:
                st.error(f"⏳ Rate limit reached: {exc}")
            except LLMError as exc:
                st.error(f"❌ AI generation error: {exc}")
            except Exception as exc:
                st.error(f"❌ Analysis error: {exc}")


# -----------------------------------------------------------------------------
# 7. Main Conversation Feed / Minimal Welcome Screen
# -----------------------------------------------------------------------------
pending_action = st.session_state.pending_action

if not messages and not pending_action:
    st.markdown(
        """
        <div class="welcome-wrap">
            <div class="welcome-title">ResearchMate AI</div>
            <div class="welcome-subtitle">Your AI-powered research assistant.</div>
            <div class="welcome-desc">
                Upload your research papers and ask questions, summarize findings,
                compare studies, or explore research gaps.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    with st.container(height=540, border=False, autoscroll=True, key="chat_scroll_feed"):
        for msg in messages:
            avatar = "🧑‍💻" if msg["role"] == "user" else "🎓"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    _render_citations(msg.get("citations", []))

# -----------------------------------------------------------------------------
# 8. Fixed Bottom Input Container (Attachment Chips + Integrated Upload Input)
# -----------------------------------------------------------------------------
with st.bottom:
    if conv_docs:
        with st.container(horizontal=True, wrap=True, gap="small", key="attachment_strip"):
            for doc in conv_docs:
                d_id = doc["document_id"]
                d_title = doc["paper_title"]
                short_name = d_title if len(d_title) <= 28 else d_title[:25] + "…"
                if st.button(
                    f"📄 {short_name}  ·  Ready  ✕",
                    key=f"detach_{conv_id}_{d_id}",
                    help=f"Click to remove '{d_title}' from this conversation",
                ):
                    conv_store.remove_document(conv_id, d_id)
                    if not conv_store.is_document_attached_anywhere(d_id):
                        try:
                            doc_manager.delete_paper(d_id)
                        except Exception:
                            pass
                    st.rerun()

    chat_submission = st.chat_input(
        placeholder="Ask anything about your research papers...",
        accept_file="multiple",
        file_type=["pdf"],
        key="main_chat_input",
    )

# -----------------------------------------------------------------------------
# 9. Dispatch Selected Action OR Chat Submission (Files + Question)
# -----------------------------------------------------------------------------
if pending_action:
    st.session_state.pending_action = None
    _execute_research_action(pending_action, conv_doc_ids, conv_doc_titles)

elif chat_submission:
    submitted_text = (chat_submission.text or "").strip()
    submitted_files = list(getattr(chat_submission, "files", []) or [])

    if submitted_files:
        newly_added = _ingest_uploaded_files(submitted_files, conv_id)
        # Refresh conversation's attached documents
        conv_docs = conv_store.get_conversation_documents(conv_id)
        conv_doc_ids = [d["document_id"] for d in conv_docs]
        conv_doc_titles = {d["document_id"]: d["paper_title"] for d in conv_docs}

        if not submitted_text:
            if newly_added:
                conv_store.add_message(conv_id, "user", f"Uploaded {', '.join(newly_added)}.")
            st.rerun()

    if submitted_text:
        user_display = (
            f"📎 [{', '.join(f.name for f in submitted_files)}]\n\n{submitted_text}"
            if submitted_files
            else submitted_text
        )
        conv_store.add_message(conv_id, "user", user_display)

        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(user_display)

        if not conv_doc_ids:
            with st.chat_message("assistant", avatar="🎓"):
                reply = "Please attach at least one PDF research paper using the **+** button in the chat input below so I can answer with grounded citations."
                st.markdown(reply)
                conv_store.add_message(conv_id, "assistant", reply)
                st.rerun()
        else:
            with st.chat_message("assistant", avatar="🎓"):
                with st.spinner("Searching attached paper(s) and generating grounded response..."):
                    try:
                        recent_msgs = conv_store.get_messages(conv_id)[-8:]
                        history_tuples = [
                            (m["role"], m["content"])
                            for m in recent_msgs[:-1]
                            if not m["content"].startswith("Uploaded ")
                        ]

                        rag_res = rag_pipeline.answer_question(
                            query=submitted_text,
                            conversation_history=history_tuples,
                            filter_doc_ids=conv_doc_ids if len(conv_doc_ids) > 1 else None,
                            document_id=conv_doc_ids[0] if len(conv_doc_ids) == 1 else None,
                        )
                        answer_text = rag_res.get("answer", "")
                        citations = rag_res.get("citations", [])

                        conv_store.add_message(
                            conversation_id=conv_id,
                            role="assistant",
                            content=answer_text,
                            citations=citations,
                        )
                        st.rerun()
                    except APIKeyMissingError:
                        st.error("🔑 API key missing. Please configure `GROQ_API_KEY` in your `.env` file.")
                    except ModelNotFoundError as exc:
                        st.error(f"❌ Model unavailable: {exc}")
                    except AuthenticationError as exc:
                        st.error(f"🔑 Authentication failed: {exc}")
                    except RateLimitError as exc:
                        st.error(f"⏳ Rate limit reached: {exc}")
                    except LLMError as exc:
                        st.error(f"❌ AI generation error: {exc}")
                    except Exception as exc:
                        st.error(f"❌ Analysis error: {exc}")
