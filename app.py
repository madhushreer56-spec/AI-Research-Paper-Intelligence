"""
ResearchMate AI: Your Personal AI-Powered Research Assistant.

Features:
- Single-user salted PBKDF2-SHA256 password-protected Login gate
- Always opens a fresh, empty New Chat immediately after login
- Conversation-focused collapsible sidebar with Logout and preserved history
- Dedicated top navigation tabs: Chat, Summary, Comparison, Literature Review,
  Research Gaps, Methodology, Key Findings
- Per-conversation result storage with automatic outdated-result detection
- Integrated PDF upload inside the Chat tab's bottom chat input
"""

import html
import json
from pathlib import Path
from typing import Any, Dict, List
from dotenv import load_dotenv
import streamlit as st
import streamlit.components.v1 as components

load_dotenv(
    dotenv_path=Path(__file__).resolve().parent / ".env",
    override=True,
    interpolate=False,
)

from src.auth import authenticate_account, register_user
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
from utils.answer_formatter import (
    build_clean_copy_text,
    clean_answer_markdown,
    format_comparison_for_display,
    format_insights_for_display,
    format_summary_for_display,
    markdown_to_clean_plain_text,
    markdown_to_rich_html,
)
from utils.citations import aggregate_source_references, format_aggregated_sources_markdown
from utils.helpers import generate_doc_id

# -----------------------------------------------------------------------------
# 1. Page Configuration & Global Academic SaaS Styling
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

    :root {
        --rm-bg-main: #111827;
        --rm-bg-sidebar: #1F2937;
        --rm-bg-panel: #273449;
        --rm-bg-input: #1F2937;
        --rm-accent: #2563EB;
        --rm-accent-hover: #3B82F6;
        --rm-text-primary: #E5E7EB;
        --rm-text-secondary: #9CA3AF;
        --rm-border: #374151;
    }

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {
        background-color: #111827 !important;
        color: #E5E7EB !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    [data-testid="stHeader"] {
        border-bottom: 1px solid #374151;
    }

    [data-testid="stDecoration"] {
        display: none;
    }

    .stMainBlockContainer {
        padding-top: 3.85rem !important;
        padding-bottom: 1rem !important;
        max-width: 960px;
    }

    /* Typography */
    h1, h2, h3, h4, h5, h6, p, li, label, span {
        color: #E5E7EB;
    }
    small, .stCaption, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: #9CA3AF !important;
    }
    a {
        color: #60A5FA !important;
    }
    hr {
        border-color: #374151 !important;
    }

    /* Sidebar Dark Navy Surface */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background-color: #1F2937 !important;
        border-right: 1px solid #374151 !important;
        color: #E5E7EB !important;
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
    section[data-testid="stSidebar"] button p {
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        font-size: 0.85rem;
    }
    .brand-header {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: #E5E7EB;
        padding: 4px 0 2px 0;
    }
    .brand-sub {
        font-size: 0.78rem;
        color: #9CA3AF;
        margin-bottom: 10px;
    }
    .sidebar-section-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #9CA3AF;
        margin: 10px 0 4px 0;
    }

    /* Buttons (Primary Accent #2563EB, Hover #3B82F6, Secondary #1F2937) */
    button[kind="primary"],
    [data-testid="baseButton-primary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #2563EB !important;
        border-radius: 8px !important;
    }
    button[kind="primary"]:hover,
    [data-testid="baseButton-primary"]:hover {
        background-color: #3B82F6 !important;
        border-color: #3B82F6 !important;
    }
    button[kind="secondary"],
    [data-testid="baseButton-secondary"] {
        background-color: #1F2937 !important;
        color: #E5E7EB !important;
        border: 1px solid #374151 !important;
        border-radius: 8px !important;
    }
    button[kind="secondary"]:hover,
    [data-testid="baseButton-secondary"]:hover {
        background-color: #273449 !important;
        border-color: #3B82F6 !important;
        color: #FFFFFF !important;
    }

    /* Content Panels & Cards (#273449) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #273449 !important;
        border: 1px solid #374151 !important;
        border-radius: 12px !important;
    }

    /* Inputs (#1F2937) */
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    input[type="text"],
    input[type="password"],
    input[type="email"] {
        background-color: #1F2937 !important;
        color: #E5E7EB !important;
        border: 1px solid #374151 !important;
        border-radius: 8px !important;
    }
    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {
        border-color: #2563EB !important;
        box-shadow: 0 0 0 1px #2563EB !important;
    }
    [data-testid="stTextInput"] input::placeholder {
        color: #9CA3AF !important;
    }
    [data-testid="stTextInput"] button {
        background-color: transparent !important;
        color: #9CA3AF !important;
    }

    /* Chat Bottom Container & Chat Input */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        background-color: #111827 !important;
        border-top: 1px solid #374151;
    }
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div {
        background-color: #1F2937 !important;
        border: 1px solid #374151 !important;
        border-radius: 12px !important;
    }
    [data-testid="stChatInput"] textarea {
        background-color: #1F2937 !important;
        color: #E5E7EB !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #9CA3AF !important;
    }
    [data-testid="stChatInput"] button {
        color: #E5E7EB !important;
    }
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
    }
    [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"]:hover {
        background-color: #3B82F6 !important;
    }

    /* Chat Message Bubbles */
    [data-testid="stChatMessage"] {
        background-color: #273449 !important;
        border: 1px solid #374151 !important;
        border-radius: 12px !important;
        padding: 0.9rem 1.05rem !important;
        margin-bottom: 0.65rem !important;
    }
    [data-testid="stChatMessage"][aria-label*="user"],
    .stChatMessage:has([data-testid="stChatMessageAvatarUser"]) {
        background-color: #1F2937 !important;
    }

    /* Collapsible Sources & References Expander */
    [data-testid="stExpander"],
    [data-testid="stExpander"] details {
        background-color: #1F2937 !important;
        border: 1px solid #374151 !important;
        border-radius: 10px !important;
        margin-top: 6px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary p {
        color: #E5E7EB !important;
        font-weight: 500 !important;
    }
    [data-testid="stExpander"] summary:hover {
        color: #3B82F6 !important;
    }

    /* Alerts & Status Callouts */
    [data-testid="stAlert"] {
        background-color: #1F2937 !important;
        border: 1px solid #374151 !important;
        border-radius: 10px !important;
        color: #E5E7EB !important;
    }
    [data-testid="stSpinner"] p {
        color: #9CA3AF !important;
    }

    /* Code Blocks */
    pre, code {
        background-color: #111827 !important;
        color: #E5E7EB !important;
        border-color: #374151 !important;
    }

    /* Copy Button Iframe Seamless Transparency */
    [data-testid="stIFrame"],
    iframe[title="streamlit_components_v1.html"] {
        background: transparent !important;
        border: none !important;
    }

    /* Top Single-Row Navigation Bar */
    .st-key-nav_tabs_bar {
        border-bottom: 1px solid #374151;
        padding-top: 2px;
        padding-bottom: 10px;
        margin-bottom: 12px;
        overflow-x: auto !important;
        scrollbar-width: thin;
        position: relative;
        z-index: 2;
    }
    .st-key-nav_tabs_bar button {
        border-radius: 999px !important;
        padding: 0.28rem 0.78rem !important;
        min-height: 34px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        white-space: nowrap !important;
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
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #E5E7EB;
        margin-bottom: 6px;
    }
    .welcome-subtitle {
        font-size: 1.02rem;
        font-weight: 500;
        color: #E5E7EB;
        opacity: 0.9;
        margin-bottom: 10px;
    }
    .welcome-desc {
        font-size: 0.92rem;
        color: #9CA3AF;
        max-width: 520px;
        line-height: 1.55;
    }

    /* Independent Scrolling Areas */
    .st-key-chat_scroll_feed {
        max-height: calc(100vh - 245px) !important;
        padding-right: 6px;
    }
    .st-key-result_scroll_area {
        max-height: calc(100vh - 175px) !important;
        padding: 1rem 1.2rem !important;
        background-color: #273449 !important;
        border: 1px solid #374151 !important;
        border-radius: 12px !important;
        line-height: 1.62 !important;
    }
    .st-key-result_scroll_area table,
    [data-testid="stMarkdownContainer"] table {
        width: 100%;
        table-layout: fixed;
        word-break: break-word;
        overflow-wrap: anywhere;
        border-collapse: collapse;
        font-size: 0.9rem;
        margin: 0.75rem 0;
        background-color: #1F2937 !important;
    }
    .st-key-result_scroll_area th,
    [data-testid="stMarkdownContainer"] th {
        background-color: #111827 !important;
        color: #E5E7EB !important;
        font-weight: 600;
        text-align: left;
        padding: 9px 11px;
        border: 1px solid #374151 !important;
    }
    .st-key-result_scroll_area td,
    [data-testid="stMarkdownContainer"] td {
        padding: 8px 11px;
        border: 1px solid #374151 !important;
        color: #E5E7EB !important;
        vertical-align: top;
    }
    .st-key-result_scroll_area tr:nth-child(even) td,
    [data-testid="stMarkdownContainer"] tr:nth-child(even) td {
        background-color: #273449 !important;
    }

    /* Compact Attachment Chips in Chat Bottom Bar */
    .st-key-attachment_strip {
        padding-bottom: 4px;
    }
    .st-key-attachment_strip button {
        border-radius: 999px !important;
        padding: 2px 10px !important;
        min-height: 26px !important;
        font-size: 0.78rem !important;
        line-height: 1.2 !important;
        background-color: #1F2937 !important;
        border: 1px solid #374151 !important;
        color: #E5E7EB !important;
    }

    /* Result Page Header */
    .result-meta {
        font-size: 0.84rem;
        color: #9CA3AF;
        margin-bottom: 10px;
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
    """Attach legacy ChromaDB papers only to unowned pre-migration chats once."""
    if conv_store.has_any_document_attachments():
        return
    try:
        existing_convs = [c for c in conv_store.list_conversations() if c.get("user_id") is None]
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
# 3. Authentication Gate (Must Succeed Before Any Workspace Renders)
# -----------------------------------------------------------------------------
_AUTH_SESSION_KEYS = (
    "authenticated",
    "authenticated_user",
    "conversation_id",
    "active_tab",
    "auth_mode",
    "auth_success_notice",
    "login_identifier_field",
    "login_password_field",
    "login_show_pw",
    "reg_full_name",
    "reg_email",
    "reg_username",
    "reg_password",
    "reg_confirm_password",
    "reg_show_pw",
)


def _clear_auth_and_workspace_session() -> None:
    """Clear authentication and workspace state keys on logout."""
    for key in _AUTH_SESSION_KEYS:
        st.session_state.pop(key, None)


def _render_auth_page() -> None:
    """Render Login / Create Account landing screen and halt unauthenticated execution."""
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }
        .login-brand {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            font-size: 1.45rem;
            font-weight: 700;
            color: #E5E7EB;
            margin-bottom: 4px;
        }
        .login-heading {
            text-align: center;
            font-size: 1.35rem;
            font-weight: 600;
            color: #E5E7EB;
            margin-bottom: 4px;
        }
        .login-subtitle {
            text-align: center;
            font-size: 0.94rem;
            color: #9CA3AF;
            margin-bottom: 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "auth_mode" not in st.session_state:
        st.session_state["auth_mode"] = "login"

    _, col_center, _ = st.columns([1.15, 1.7, 1.15])
    with col_center:
        st.markdown('<div style="height: 4vh;"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="login-brand">🎓 ResearchMate AI</div>', unsafe_allow_html=True)
            st.markdown('<div class="login-heading">Welcome to ResearchMate AI</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="login-subtitle">Your AI-powered research assistant.</div>',
                unsafe_allow_html=True,
            )

            mode = st.session_state["auth_mode"]
            tab_login_col, tab_reg_col = st.columns(2, gap="small")
            with tab_login_col:
                if st.button(
                    "Login",
                    key="auth_toggle_login",
                    type="primary" if mode == "login" else "secondary",
                    use_container_width=True,
                ):
                    if mode != "login":
                        st.session_state["auth_mode"] = "login"
                        st.rerun()
            with tab_reg_col:
                if st.button(
                    "Create Account",
                    key="auth_toggle_register",
                    type="primary" if mode == "register" else "secondary",
                    use_container_width=True,
                ):
                    if mode != "register":
                        st.session_state["auth_mode"] = "register"
                        st.session_state.pop("auth_success_notice", None)
                        st.rerun()

            st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)

            if mode == "login":
                notice = st.session_state.pop("auth_success_notice", None)
                if notice:
                    st.success(notice)

                candidate_identifier = st.text_input(
                    "Username or Email Address",
                    placeholder="Enter your username or email",
                    key="login_identifier_field",
                )
                show_pw = bool(st.session_state.get("login_show_pw", False))
                candidate_pw = st.text_input(
                    "Password",
                    type="default" if show_pw else "password",
                    placeholder="Enter your password",
                    key="login_password_field",
                )
                st.checkbox(
                    "Show password",
                    value=show_pw,
                    key="login_show_pw",
                )
                login_submitted = st.button(
                    "Login",
                    type="primary",
                    use_container_width=True,
                    key="login_submit_btn",
                )

                if login_submitted:
                    is_valid, error_msg, user_profile = authenticate_account(
                        conv_store,
                        candidate_identifier,
                        candidate_pw,
                    )
                    if is_valid and user_profile:
                        st.session_state["authenticated"] = True
                        st.session_state["authenticated_user"] = user_profile
                        # Always open a fresh, empty New Chat right after login
                        st.session_state["conversation_id"] = conv_store.get_or_create_fresh_empty_conversation(
                            user_id=user_profile["user_id"]
                        )
                        st.session_state["active_tab"] = "chat"
                        for field_key in (
                            "login_identifier_field",
                            "login_password_field",
                            "login_show_pw",
                            "auth_mode",
                            "auth_success_notice",
                        ):
                            st.session_state.pop(field_key, None)
                        st.rerun()
                    else:
                        st.error(error_msg)

                st.markdown("---")
                if st.button(
                    "Don't have an account? Create Account",
                    key="switch_to_register_btn",
                    use_container_width=True,
                ):
                    st.session_state["auth_mode"] = "register"
                    st.rerun()

            else:
                full_name = st.text_input(
                    "Full Name",
                    placeholder="e.g., Dr. Jane Smith",
                    key="reg_full_name",
                )
                email = st.text_input(
                    "Email Address",
                    placeholder="name@institution.edu",
                    key="reg_email",
                )
                username = st.text_input(
                    "Username",
                    placeholder="3–32 characters (letters, numbers, _ . -)",
                    key="reg_username",
                )
                reg_show_pw = bool(st.session_state.get("reg_show_pw", False))
                reg_password = st.text_input(
                    "Password",
                    type="default" if reg_show_pw else "password",
                    placeholder="Min 8 chars with uppercase, lowercase, and number",
                    key="reg_password",
                )
                reg_confirm_password = st.text_input(
                    "Confirm Password",
                    type="default" if reg_show_pw else "password",
                    placeholder="Re-enter your password",
                    key="reg_confirm_password",
                )
                st.checkbox(
                    "Show passwords",
                    value=reg_show_pw,
                    key="reg_show_pw",
                )
                register_submitted = st.button(
                    "Create Account",
                    type="primary",
                    use_container_width=True,
                    key="reg_submit_btn",
                )

                if register_submitted:
                    ok, msg, _created_user = register_user(
                        store=conv_store,
                        full_name=full_name,
                        email=email,
                        username=username,
                        password=reg_password,
                        confirm_password=reg_confirm_password,
                    )
                    if ok:
                        for reg_key in (
                            "reg_full_name",
                            "reg_email",
                            "reg_username",
                            "reg_password",
                            "reg_confirm_password",
                            "reg_show_pw",
                        ):
                            st.session_state.pop(reg_key, None)
                        st.session_state["auth_mode"] = "login"
                        st.session_state["auth_success_notice"] = (
                            "Account created successfully. Please log in with your credentials."
                        )
                        st.rerun()
                    else:
                        st.error(msg)

                st.markdown("---")
                if st.button(
                    "Already have an account? Back to Login",
                    key="switch_to_login_btn",
                    use_container_width=True,
                ):
                    st.session_state["auth_mode"] = "login"
                    st.rerun()


_auth_user_session = st.session_state.get("authenticated_user")
_valid_session_user = (
    bool(st.session_state.get("authenticated", False))
    and isinstance(_auth_user_session, dict)
    and bool(_auth_user_session.get("user_id"))
    and conv_store.get_user_by_id(_auth_user_session["user_id"]) is not None
)

if not _valid_session_user:
    if st.session_state.get("authenticated"):
        _clear_auth_and_workspace_session()
    _render_auth_page()
    st.stop()

current_user: Dict[str, Any] = _auth_user_session
current_user_id: str = current_user["user_id"]

# -----------------------------------------------------------------------------
# 4. Authenticated Session & Workspace State Initialization (User-Scoped)
# -----------------------------------------------------------------------------
if "conversation_id" not in st.session_state or not conv_store.get_conversation(
    st.session_state["conversation_id"],
    user_id=current_user_id,
):
    st.session_state["conversation_id"] = conv_store.get_or_create_fresh_empty_conversation(
        user_id=current_user_id
    )

if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "chat"

conv_id: str = st.session_state["conversation_id"]

# -----------------------------------------------------------------------------
# 5. Left Sidebar (Conversations Only + Logout — No Uploaded Papers Section)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand-header">🎓 ResearchMate AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">AI Academic Research Assistant</div>', unsafe_allow_html=True)

    if st.button("＋ New Chat", key="btn_new_chat", use_container_width=True, type="primary"):
        new_conv_id = conv_store.create_conversation(
            title="New Research Chat",
            user_id=current_user_id,
        )
        st.session_state["conversation_id"] = new_conv_id
        st.session_state["active_tab"] = "chat"
        st.rerun()

    st.markdown('<div class="sidebar-section-label">Conversations</div>', unsafe_allow_html=True)

    conversations = conv_store.list_conversations(user_id=current_user_id)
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
                    st.session_state["conversation_id"] = c_id
                    st.session_state["active_tab"] = "chat"
                    st.rerun()
        with col_del:
            if st.button("✕", key=f"conv_del_{c_id}", help="Delete conversation", use_container_width=True):
                attached = conv_store.get_conversation_documents(c_id, user_id=current_user_id)
                conv_store.delete_conversation(c_id, user_id=current_user_id)
                for doc in attached:
                    d_id = doc["document_id"]
                    if not conv_store.is_document_attached_anywhere(d_id):
                        try:
                            doc_manager.delete_paper(d_id)
                        except Exception:
                            pass
                if c_id == conv_id:
                    st.session_state["conversation_id"] = conv_store.get_or_create_fresh_empty_conversation(
                        user_id=current_user_id
                    )
                    st.session_state["active_tab"] = "chat"
                st.rerun()

    st.markdown("---")
    display_name = current_user.get("full_name") or current_user.get("username", "")
    display_handle = current_user.get("username", "")
    if display_name:
        st.caption(f"Signed in as {display_name} (@{display_handle})")
    if st.button("🚪 Logout", key="btn_logout", use_container_width=True):
        _clear_auth_and_workspace_session()
        st.rerun()

# Refresh active conversation documents & messages (strictly scoped to current_user_id)
conv_docs = conv_store.get_conversation_documents(conv_id, user_id=current_user_id)
conv_doc_ids: List[str] = [d["document_id"] for d in conv_docs]
conv_doc_titles: Dict[str, str] = {d["document_id"]: d["paper_title"] for d in conv_docs}
messages = conv_store.get_messages(conv_id, user_id=current_user_id)

# -----------------------------------------------------------------------------
# 6. Top Single-Row Navigation Bar (7 Dedicated Workspace Pages)
# -----------------------------------------------------------------------------
NAV_TABS = [
    ("chat", "Chat", "Ask questions and upload research papers"),
    ("summary", "Summary", "View or generate structured summary"),
    ("comparison", "Comparison", "Compare uploaded papers side by side"),
    ("literature_review", "Literature Review", "View or generate connected academic literature review"),
    ("research_gaps", "Research Gaps", "Explore explicitly stated and inferred research gaps"),
    ("methodology", "Methodology", "Inspect methodologies, models, algorithms, datasets, and setup"),
    ("key_findings", "Key Findings", "Review major findings and scientific contributions"),
]

with st.container(horizontal=True, wrap=False, gap="small", key="nav_tabs_bar"):
    for tab_key, tab_label, tab_help in NAV_TABS:
        is_current = st.session_state["active_tab"] == tab_key
        if st.button(
            tab_label,
            key=f"nav_tab_{tab_key}",
            type="primary" if is_current else "secondary",
            help=tab_help,
        ):
            if not is_current:
                st.session_state["active_tab"] = tab_key
                st.rerun()

# -----------------------------------------------------------------------------
# 7. Shared Helpers for Rendering, File Ingestion & Result Generation
# -----------------------------------------------------------------------------
def _format_summary_markdown(title: str, sum_res: Dict[str, Any]) -> str:
    """Format a PaperSummarizer output dictionary into clean academic Markdown."""
    return format_summary_for_display(title, sum_res)


def _ingest_uploaded_files(
    files: List[Any], target_conv_id: str, owner_user_id: str
) -> List[str]:
    """Process newly attached PDFs automatically and attach them strictly to target_conv_id."""
    added_names: List[str] = []
    status_placeholder = st.empty()
    progress_bar = st.progress(0.0)

    for idx, f in enumerate(files):
        filename = f.name
        file_bytes = f.getvalue()
        candidate_doc_id = generate_doc_id(filename, file_bytes)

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
                user_id=owner_user_id,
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
                user_id=owner_user_id,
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


def _render_copy_answer_button(clean_markdown: str, button_id: str) -> None:
    """Render a dark-themed Copy Answer button copying clean HTML + formatted plain text."""
    copy_plain = markdown_to_clean_plain_text(clean_markdown)
    if not copy_plain:
        return
    copy_html = markdown_to_rich_html(clean_markdown)
    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in button_id)
    plain_json = json.dumps(copy_plain)
    html_json = json.dumps(copy_html)

    btn_markup = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      html, body {{
        margin: 0;
        padding: 0;
        background: transparent;
        overflow: hidden;
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      }}
      .copy-row {{
        display: flex;
        align-items: center;
        padding: 2px 0;
      }}
      .copy-btn {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: #1F2937;
        color: #E5E7EB;
        border: 1px solid #374151;
        border-radius: 8px;
        padding: 6px 13px;
        font-size: 12.5px;
        font-weight: 500;
        cursor: pointer;
        transition: background-color 0.15s ease, border-color 0.15s ease;
      }}
      .copy-btn:hover {{
        background-color: #273449;
        border-color: #3B82F6;
        color: #FFFFFF;
      }}
      .copy-btn.copied {{
        background-color: #2563EB;
        border-color: #2563EB;
        color: #FFFFFF;
      }}
    </style>
    </head>
    <body>
      <div class="copy-row">
        <button id="btn_{safe_id}" class="copy-btn" type="button" data-testid="copy-answer-btn" aria-label="Copy Answer">
          <span>📋 Copy Answer</span>
        </button>
      </div>
      <script>
        (function() {{
          const btn = document.getElementById("btn_{safe_id}");
          const plainText = {plain_json};
          const richHtml = {html_json};

          async function copyToClipboard() {{
            let copied = false;
            try {{
              if (navigator.clipboard && window.ClipboardItem) {{
                const item = new ClipboardItem({{
                  "text/html": new Blob([richHtml], {{ type: "text/html" }}),
                  "text/plain": new Blob([plainText], {{ type: "text/plain" }})
                }});
                await navigator.clipboard.write([item]);
                copied = true;
              }}
            }} catch (e) {{}}

            if (!copied) {{
              try {{
                if (navigator.clipboard && navigator.clipboard.writeText) {{
                  await navigator.clipboard.writeText(plainText);
                  copied = true;
                }}
              }} catch (e) {{}}
            }}

            if (!copied) {{
              const ta = document.createElement("textarea");
              ta.value = plainText;
              ta.style.position = "fixed";
              ta.style.left = "-9999px";
              document.body.appendChild(ta);
              ta.focus();
              ta.select();
              try {{
                copied = document.execCommand("copy");
              }} catch (e) {{}}
              document.body.removeChild(ta);
            }}

            if (copied) {{
              btn.classList.add("copied");
              btn.setAttribute("data-copied", "true");
              btn.innerHTML = "<span>✓ Copied Answer</span>";
              setTimeout(() => {{
                btn.classList.remove("copied");
                btn.removeAttribute("data-copied");
                btn.innerHTML = "<span>📋 Copy Answer</span>";
              }}, 2000);
            }}
          }}

          btn.addEventListener("click", copyToClipboard);
        }})();
      </script>
    </body>
    </html>
    """
    components.html(btn_markup, height=38, scrolling=False)


def _render_sources_and_references(citations: List[Dict[str, Any]]) -> None:
    """Render consolidated, deduplicated Sources & References only when valid metadata exists."""
    aggregated = aggregate_source_references(citations)
    if not aggregated:
        return
    sources_md = format_aggregated_sources_markdown(citations)
    if not sources_md:
        return
    with st.expander(f"Sources & References ({len(aggregated)})", expanded=False):
        st.markdown(sources_md)


def _render_answer_footer(
    clean_markdown: str, citations: List[Dict[str, Any]], button_id: str
) -> None:
    """Consistent Copy Answer + Sources & References rendering across all research operations."""
    _render_copy_answer_button(clean_markdown, button_id=button_id)
    _render_sources_and_references(citations)


def _generate_and_store_result(
    result_type: str,
    target_conv_id: str,
    doc_ids: List[str],
    doc_titles: Dict[str, str],
    owner_user_id: str,
) -> bool:
    """Execute backend synthesis for result_type and persist it independently for target_conv_id."""
    titles_list = [doc_titles.get(d, "Research Paper") for d in doc_ids]
    try:
        answer_text = ""
        citations: List[Dict[str, Any]] = []

        if result_type == "summary":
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

        elif result_type == "comparison":
            comp_res = comparator.compare_papers(doc_ids, paper_titles=doc_titles)
            answer_text = format_comparison_for_display(comp_res)
            citations = comp_res.get("citations", [])

        elif result_type == "literature_review":
            lit_res = research_tools.generate_literature_review(doc_ids)
            citations = lit_res.get("citations", [])
            answer_text = clean_answer_markdown(
                lit_res.get("review_markdown", ""),
                preserve_missing_notice=not bool(citations),
                strip_inline_file_citations=True,
            )

        elif result_type == "research_gaps":
            if len(doc_ids) >= 2:
                gaps_res = insights_engine.generate_insights(doc_ids, paper_titles=doc_titles)
                answer_text = format_insights_for_display(gaps_res)
                citations = gaps_res.get("citations", [])
            else:
                gap_query = (
                    "Identify the research gaps supported by this paper. "
                    "Organize the response cleanly into two sections: "
                    "(1) Explicitly Stated Limitations & Future Directions, and "
                    "(2) Inferred Research Gaps derived from the methodology, scope, and constraints."
                )
                gap_res = rag_pipeline.answer_question(query=gap_query, document_id=doc_ids[0])
                citations = gap_res.get("citations", [])
                answer_text = clean_answer_markdown(
                    gap_res.get("answer", ""),
                    preserve_missing_notice=not bool(citations),
                    strip_inline_file_citations=True,
                )

        elif result_type == "methodology":
            meth_sections = []
            seen_cits = {}
            for d_id in doc_ids:
                p_title = doc_titles.get(d_id, "Research Paper")
                meth_res = research_tools.explain_methodology(d_id, beginner_friendly=False)
                header = f"### {p_title}\n\n" if len(doc_ids) > 1 else ""
                meth_body = clean_answer_markdown(
                    meth_res.get("explanation_markdown", ""),
                    preserve_missing_notice=not bool(meth_res.get("citations")),
                    strip_inline_file_citations=True,
                )
                meth_sections.append(header + meth_body)
                for c in meth_res.get("citations", []):
                    ckey = (c.get("document_id") or c.get("paper_title"), c.get("page_number"))
                    if ckey not in seen_cits:
                        seen_cits[ckey] = c
            answer_text = "\n\n---\n\n".join(meth_sections)
            citations = list(seen_cits.values())

        elif result_type == "key_findings":
            find_res = rag_pipeline.answer_question(
                query=(
                    "Extract and synthesize the major scientific findings, empirical results, "
                    "performance metrics, and primary contributions established in the uploaded paper(s)."
                ),
                filter_doc_ids=doc_ids if len(doc_ids) > 1 else None,
                document_id=doc_ids[0] if len(doc_ids) == 1 else None,
            )
            citations = find_res.get("citations", [])
            answer_text = clean_answer_markdown(
                find_res.get("answer", ""),
                preserve_missing_notice=not bool(citations),
                strip_inline_file_citations=True,
            )

        conv_store.save_research_result(
            conversation_id=target_conv_id,
            result_type=result_type,
            content=answer_text,
            document_ids=doc_ids,
            paper_titles=titles_list,
            citations=citations,
            user_id=owner_user_id,
        )
        return True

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
    return False


# -----------------------------------------------------------------------------
# 8. Render Active Page (Chat Tab OR Dedicated Research Result Page)
# -----------------------------------------------------------------------------
RESULT_PAGE_META = {
    "summary": ("Structured Paper Summary", "Executive overview and structured dimensions across uploaded paper(s)."),
    "comparison": ("Multi-Paper Comparative Analysis", "Side-by-side comparison across objectives, methodology, algorithms, datasets, results, contributions, and limitations."),
    "literature_review": ("Academic Literature Review", "Connected synthesis across the uploaded research papers."),
    "research_gaps": ("Research Gaps Analysis", "Explicitly stated limitations and future directions separated from AI-inferred opportunities."),
    "methodology": ("Methodology & Technical Analysis", "Detailed breakdown of methodologies, models, algorithms, datasets, and experimental setup."),
    "key_findings": ("Key Findings & Contributions", "Major empirical outcomes, benchmarks, and scientific contributions."),
}

active_tab: str = st.session_state["active_tab"]

if active_tab == "chat":
    # ---- CHAT TAB: Conversation Feed + Fixed Bottom Input ----
    if not messages:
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
            for idx_m, msg in enumerate(messages):
                avatar = "🧑‍💻" if msg["role"] == "user" else "🎓"
                with st.chat_message(msg["role"], avatar=avatar):
                    if msg["role"] == "assistant":
                        msg_citations = msg.get("citations", [])
                        prev_user_query = ""
                        if idx_m > 0 and messages[idx_m - 1].get("role") == "user":
                            prev_user_query = messages[idx_m - 1].get("content", "")
                        clean_msg = build_clean_copy_text(
                            msg["content"],
                            query=prev_user_query,
                            has_context=bool(msg_citations),
                        )
                        st.markdown(clean_msg)
                        if msg_citations or "Please attach at least one PDF" not in clean_msg:
                            _render_answer_footer(
                                clean_msg,
                                msg_citations,
                                button_id=f"chat_{msg.get('id', idx_m)}",
                            )
                    else:
                        st.markdown(msg["content"])

    # Fixed bottom chat input + compact attachment chips (Exclusive to Chat tab)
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
                        conv_store.remove_document(conv_id, d_id, user_id=current_user_id)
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

    if chat_submission:
        submitted_text = (chat_submission.text or "").strip()
        submitted_files = list(getattr(chat_submission, "files", []) or [])

        if submitted_files:
            newly_added = _ingest_uploaded_files(submitted_files, conv_id, current_user_id)
            conv_docs = conv_store.get_conversation_documents(conv_id, user_id=current_user_id)
            conv_doc_ids = [d["document_id"] for d in conv_docs]
            conv_doc_titles = {d["document_id"]: d["paper_title"] for d in conv_docs}

            if not submitted_text:
                if newly_added:
                    conv_store.add_message(
                        conv_id,
                        "user",
                        f"Uploaded {', '.join(newly_added)}.",
                        user_id=current_user_id,
                    )
                st.rerun()

        if submitted_text:
            user_display = (
                f"📎 [{', '.join(f.name for f in submitted_files)}]\n\n{submitted_text}"
                if submitted_files
                else submitted_text
            )
            conv_store.add_message(conv_id, "user", user_display, user_id=current_user_id)

            if not conv_doc_ids:
                reply = (
                    "Please attach at least one PDF research paper using the **+** button "
                    "in the chat input below so I can answer with grounded citations."
                )
                conv_store.add_message(conv_id, "assistant", reply, user_id=current_user_id)
                st.rerun()
            else:
                with st.spinner("Searching attached paper(s) and generating grounded response..."):
                    try:
                        recent_msgs = conv_store.get_messages(conv_id, user_id=current_user_id)[-8:]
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
                        conv_store.add_message(
                            conversation_id=conv_id,
                            role="assistant",
                            content=rag_res.get("answer", ""),
                            citations=rag_res.get("citations", []),
                            user_id=current_user_id,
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

else:
    # ---- DEDICATED RESEARCH RESULT PAGE (No Chat Input Here) ----
    page_title, page_desc = RESULT_PAGE_META.get(
        active_tab, ("Research Result", "Dedicated analysis view.")
    )
    stored_result = conv_store.get_research_result(conv_id, active_tab, user_id=current_user_id)

    header_col, action_col = st.columns([4.4, 1.8], vertical_alignment="center")
    with header_col:
        st.markdown(f"### {page_title}")
        if conv_doc_ids:
            papers_str = ", ".join(f"<code>{html.escape(conv_doc_titles[d])}</code>" for d in conv_doc_ids)
            st.markdown(f'<div class="result-meta">Current papers: {papers_str}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-meta">{page_desc}</div>', unsafe_allow_html=True)

    with action_col:
        can_generate = (
            len(conv_doc_ids) >= 2 if active_tab == "comparison" else len(conv_doc_ids) >= 1
        )
        if stored_result and can_generate:
            if st.button("🔄 Regenerate", key=f"regen_{active_tab}", use_container_width=True):
                with st.spinner(f"Updating {page_title}..."):
                    if _generate_and_store_result(
                        active_tab, conv_id, conv_doc_ids, conv_doc_titles, current_user_id
                    ):
                        st.rerun()

    # Case 1: No papers attached yet and no stored result
    if not conv_doc_ids and not stored_result:
        st.info(
            "No research papers are attached to this conversation yet. "
            "Switch to the **Chat** tab and attach one or more PDFs using the **+** button inside the chat input."
        )

    # Case 2: Comparison requested with fewer than 2 papers and no stored comparison
    elif active_tab == "comparison" and len(conv_doc_ids) < 2 and not stored_result:
        st.info(
            "Multi-paper comparison requires at least **two** uploaded research papers in this conversation. "
            "Please return to the **Chat** tab and upload a second PDF."
        )

    # Case 3: No stored result yet, requirements met -> generate automatically & store independently
    elif stored_result is None and can_generate:
        with st.spinner(f"Generating {page_title}..."):
            if _generate_and_store_result(
                active_tab, conv_id, conv_doc_ids, conv_doc_titles, current_user_id
            ):
                st.rerun()

    # Case 4: Stored result exists -> check document freshness and display cleanly
    elif stored_result is not None:
        saved_ids = sorted(stored_result.get("document_ids", []))
        current_ids = sorted(conv_doc_ids)
        is_outdated = saved_ids != current_ids

        if is_outdated:
            old_titles = stored_result.get("paper_titles") or stored_result.get("document_ids", [])
            old_str = ", ".join(old_titles) if old_titles else "previous documents"
            warn_col, btn_col = st.columns([4.5, 1.8], vertical_alignment="center")
            with warn_col:
                st.warning(
                    f"**Outdated Result:** This {page_title.lower()} was generated for `{old_str}`. "
                    "Your attached papers have changed since then."
                )
            with btn_col:
                if can_generate:
                    if st.button(
                        "Regenerate Now",
                        key=f"regen_outdated_{active_tab}",
                        type="primary",
                        use_container_width=True,
                    ):
                        with st.spinner(f"Regenerating {page_title} for current papers..."):
                            if _generate_and_store_result(
                                active_tab, conv_id, conv_doc_ids, conv_doc_titles, current_user_id
                            ):
                                st.rerun()
                else:
                    st.caption("Attach required papers in Chat to regenerate.")

        res_citations = stored_result.get("citations", [])
        clean_result_body = build_clean_copy_text(
            stored_result.get("content", ""),
            has_context=bool(res_citations),
        )
        with st.container(height=580, border=True, key="result_scroll_area"):
            st.markdown(clean_result_body)
        _render_answer_footer(
            clean_result_body,
            res_citations,
            button_id=f"tab_{conv_id}_{active_tab}",
        )
