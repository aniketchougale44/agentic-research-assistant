"""
Streamlit UI for the Agentic Research Assistant.

Shows:
  - Chat interface with the agent
  - Live "agent trace" panel: tool calls, critic verdict, retries
  - Knowledge base uploader
  - Session memory viewer
"""

import os
import time
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Agentic Research Assistant",
    page_icon="🔎",
    layout="wide",
)

# ── Custom CSS for a polished dark look ──────────────────────────────────────
st.markdown("""
<style>
.stApp { background-color: #0E1117; }

.agent-card {
    background: #1A1D27;
    border: 1px solid #2D3142;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 12px;
}

.stat-pill {
    display: inline-block;
    background: #26215C;
    color: #CECBF6;
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 12px;
    margin-right: 8px;
    border: 1px solid #534AB7;
}

.stat-pill-green {
    background: #173404;
    color: #C0DD97;
    border: 1px solid #3B6D11;
}

.stat-pill-amber {
    background: #412402;
    color: #FAC775;
    border: 1px solid #854F0B;
}

.tool-tag {
    display: inline-block;
    background: #04342C;
    color: #9FE1CB;
    border: 1px solid #0F6E56;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 12px;
    font-family: monospace;
    margin-right: 6px;
    margin-bottom: 4px;
}

.section-label {
    font-size: 11px;
    font-weight: 600;
    color: #888780;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 12px 0 6px;
}

.header-title {
    font-size: 28px;
    font-weight: 600;
    background: linear-gradient(90deg, #7F77DD, #5DCAA5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}

.header-sub {
    color: #888780;
    font-size: 14px;
    margin-top: 4px;
}
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "last_trace" not in st.session_state:
    st.session_state.last_trace = None


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="header-title">🔎 Agentic Research Assistant</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="header-sub">Multi-tool ReAct agent · LangGraph · Web search · Wikipedia · '
    'Local knowledge base · Critic self-verification · pgvector memory</p>',
    unsafe_allow_html=True,
)
st.markdown("---")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    api_url = st.text_input("API base URL", value=API_BASE, help="Use http://app:8000 when running via Docker Compose, or http://localhost:8000 when running locally.")

    # Health check
    try:
        health = requests.get(f"{api_url}/health", timeout=3)
        if health.ok:
            st.success("API connected", icon="✅")
        else:
            st.error("API unreachable", icon="⚠️")
    except Exception:
        st.error("API unreachable — is the backend running?", icon="⚠️")

    st.markdown("---")
    st.markdown("### 📚 Knowledge base")
    st.caption("Add text the agent can search via the knowledge_base_search tool.")

    kb_source = st.text_input("Source name", placeholder="e.g. company_handbook.txt")
    kb_content = st.text_area("Content", placeholder="Paste text content here...", height=120)

    if st.button("➕ Add to knowledge base", use_container_width=True):
        if kb_source and kb_content:
            with st.spinner("Embedding and storing..."):
                resp = requests.post(
                    f"{api_url}/knowledge/add",
                    json={"source": kb_source, "content": kb_content},
                )
            if resp.ok:
                st.success(f"Added '{kb_source}' to knowledge base")
            else:
                st.error(f"Error: {resp.text}")
        else:
            st.warning("Please provide both source name and content")

    st.markdown("---")
    st.markdown("### 🧠 Session")
    if st.session_state.session_id:
        st.code(st.session_state.session_id, language=None)
        if st.button("📜 View memory", use_container_width=True):
            with st.spinner("Loading history..."):
                resp = requests.get(f"{api_url}/session/{st.session_state.session_id}/history")
            if resp.ok:
                history = resp.json()["messages"]
                st.json(history)
    else:
        st.caption("No session yet — ask a question to start one.")

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.session_state.last_trace = None
        st.rerun()


# ── Main layout ───────────────────────────────────────────────────────────────
col_chat, col_trace = st.columns([2, 1])

with col_chat:
    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask the research assistant anything..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Researching... (agent is calling tools and self-verifying)"):
                start = time.time()
                try:
                    resp = requests.post(
                        f"{api_url}/research",
                        json={
                            "question": prompt,
                            "session_id": st.session_state.session_id,
                        },
                        timeout=120,
                    )
                except requests.exceptions.RequestException as e:
                    st.error(f"Request failed: {e}")
                    resp = None

            if resp is not None and resp.ok:
                data = resp.json()
                elapsed = time.time() - start

                st.markdown(data["answer"])
                st.session_state.messages.append({"role": "assistant", "content": data["answer"]})
                st.session_state.session_id = data["session_id"]
                st.session_state.last_trace = {
                    "elapsed": elapsed,
                    "critic_retries": data["critic_retries"],
                    "message_count": data["message_count"],
                }
                st.rerun()
            elif resp is not None:
                st.error(f"API error ({resp.status_code}): {resp.text}")


with col_trace:
    st.markdown('<div class="section-label">Agent trace</div>', unsafe_allow_html=True)

    if st.session_state.last_trace:
        trace = st.session_state.last_trace

        st.markdown('<div class="agent-card">', unsafe_allow_html=True)

        st.markdown(f"**Response time:** {trace['elapsed']:.1f}s")
        st.markdown(f"**Total messages in graph:** {trace['message_count']}")

        if trace["critic_retries"] == 0:
            st.markdown(
                '<span class="stat-pill stat-pill-green">✅ Critic approved on first pass</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<span class="stat-pill stat-pill-amber">🔁 Critic requested {trace["critic_retries"]} revision(s)</span>',
                unsafe_allow_html=True,
            )

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-label">Available tools</div>', unsafe_allow_html=True)
        st.markdown(
            '<span class="tool-tag">web_search</span>'
            '<span class="tool-tag">wikipedia_lookup</span>'
            '<span class="tool-tag">knowledge_base_search</span>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-label">Pipeline</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="agent-card" style="font-size: 13px; line-height: 1.8;">
        1️⃣ <b>Agent</b> reasons about the question<br>
        2️⃣ Calls tools as needed (web/wiki/KB)<br>
        3️⃣ Drafts an answer<br>
        4️⃣ <b>Critic</b> reviews for accuracy<br>
        5️⃣ Approved → final answer<br>
        &nbsp;&nbsp;&nbsp;Rejected → agent revises
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown(
            '<div class="agent-card" style="color: #888780; font-size: 13px;">'
            'Ask a question to see the agent\'s reasoning trace — '
            'tool calls, critic verdict, and timing.'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-label">Available tools</div>', unsafe_allow_html=True)
        st.markdown(
            '<span class="tool-tag">web_search</span>'
            '<span class="tool-tag">wikipedia_lookup</span>'
            '<span class="tool-tag">knowledge_base_search</span>',
            unsafe_allow_html=True,
        )
