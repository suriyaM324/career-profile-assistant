"""
Streamlit chat app for the RAG agent.

Run:
    python -m pip install streamlit
    python -m streamlit run main.py

Needs rag_agent.py in the same folder, plus the env vars GROQ_API_KEY, QDRANT_URL, QDRANT_API_KEY.
"""
import html
import time
import uuid

import streamlit as st

import rag_agent

# ------------------------------------------------------------------ page setup
st.set_page_config(page_title="Suriya's Career Profile Assistant", page_icon="💼", layout="centered")

st.markdown(
    """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.6rem; max-width: 820px;}

/* hero */
.hero {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
    border-radius: 20px;
    padding: 26px 30px;
    margin-bottom: 18px;
    color: #fff;
    box-shadow: 0 10px 30px rgba(99, 102, 241, 0.28);
}
.hero h1 {margin: 0; font-size: 1.9rem; font-weight: 700; color: #fff; padding: 0;}
.hero p  {margin: 6px 0 0 0; opacity: 0.92; font-size: 0.98rem; color: #fff;}

/* chat bubbles */
[data-testid="stChatMessage"] {
    border-radius: 16px;
    padding: 14px 18px;
    margin-bottom: 10px;
    background: rgba(127, 127, 127, 0.08);
    border: 1px solid rgba(127, 127, 127, 0.14);
}

/* source cards */
.src {
    display: flex; align-items: center; gap: 10px;
    margin: 10px 0 2px 0; font-size: 0.92rem;
}
.badge {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: #fff; border-radius: 8px; min-width: 24px; height: 24px;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 0.8rem; font-weight: 700;
}
.score {
    margin-left: auto; font-size: 0.75rem; opacity: 0.7;
    border: 1px solid rgba(127,127,127,0.35); border-radius: 999px; padding: 1px 9px;
}

/* example buttons */
div.stButton > button {
    border-radius: 14px; border: 1px solid rgba(127,127,127,0.3);
    padding: 0.7rem 0.9rem; text-align: left; height: 100%;
    transition: all .15s ease;
}
div.stButton > button:hover {
    border-color: #8b5cf6; color: #8b5cf6; transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(139, 92, 246, 0.18);
}
</style>
""",
    unsafe_allow_html=True,
)

EXAMPLES = [   # (button label, question sent to the agent)
    ("📝 Introduce Suriya", "Give me a concise introduction to Suriya based on his resume."),
    ("🔑 Skills & strengths", "What are Suriya's key skills and strengths?"),
    ("💼 Career experience", "Tell me about Suriya's work experience and key responsibilities."),
    ("🚀 Projects & achievements", "What projects has Suriya worked on, and what did he achieve?"),
]


# ------------------------------------------------------------------ state
def init_state():
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("thread_id", str(uuid.uuid4()))
    st.session_state.setdefault("pending", None)


def new_chat():
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())     # new thread = fresh agent memory
    st.session_state.pending = None


def set_pending(q: str):
    st.session_state.pending = q


init_state()


# ------------------------------------------------------------------ ui helpers
def render_sources(sources: list):
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(
                f"<div class='src'><span class='badge'>{s['n']}</span>"
                f"<b>{html.escape(s['citation'])}</b>"
                f"<span class='score'>match {s['score']:.2f}</span></div>",
                unsafe_allow_html=True,
            )
            snippet = " ".join(s["text"].split())
            st.caption(snippet[:420] + ("…" if len(snippet) > 420 else ""))


def stream_words(text: str):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.012)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    rag_agent.TOP_K = st.slider("Passages to retrieve", 2, 12, rag_agent.TOP_K)
    st.caption(f"**Model:** `{rag_agent.GROQ_MODEL}`")
    st.caption(f"**Collection:** `{rag_agent.COLLECTION}`")
    st.divider()
    st.button("➕ New chat", on_click=new_chat, use_container_width=True)
    st.caption("Answers help others learn about Suriya and include numbered resume citations.")

# ------------------------------------------------------------------ header
st.markdown(
    "<div class='hero'><h1>💼 Suriya's Career Profile Assistant</h1>"
    "<p>Helping interviewers and others learn about Suriya's experience, skills, projects, and career background.</p></div>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ empty state: example prompts
if not st.session_state.messages and not st.session_state.pending:
    st.markdown("**Try one of these**")
    cols = st.columns(2)
    for i, (label, question) in enumerate(EXAMPLES):
        cols[i % 2].button(label, key=f"ex{i}", on_click=set_pending, args=(question,), use_container_width=True)

# ------------------------------------------------------------------ chat history
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍💻" if m["role"] == "user" else "🤖"):
        st.markdown(m["content"])
        render_sources(m.get("sources"))

# ------------------------------------------------------------------ input loop (runs on every message)
prompt = st.chat_input("Ask about Suriya's career…")
if st.session_state.pending:
    prompt, st.session_state.pending = st.session_state.pending, None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        try:
            with st.spinner("Searching your documents…"):
                result = rag_agent.ask_detailed(prompt, thread_id=st.session_state.thread_id)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.caption("Check GROQ_API_KEY, QDRANT_URL / QDRANT_API_KEY and that the Qdrant collection exists.")
            st.session_state.messages.pop()          # let the user retry the same question
            st.stop()

        st.write_stream(stream_words(result["answer"]))
        render_sources(result["sources"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    )