"""
RAG agent: LangGraph + Groq LLM + Qdrant (collection created by upload_chunks.py / qdrant_ingest.py)

Graph:
    START -> rewrite -> retrieve -> grade --relevant--> generate -> END
                ^                      |
                |__ not relevant, retries left
                                       |__ not relevant, no retries left -> no_answer -> END

Install:
    python -m pip install langgraph langchain-groq langchain-core qdrant-client fastembed

Environment variables:
    GROQ_API_KEY      (from console.groq.com)
    QDRANT_URL        e.g. https://xxxx.region.cloud.qdrant.io:6333  or  http://localhost:6333
    QDRANT_API_KEY    (cloud only)
    GROQ_MODEL        optional, overrides the default model below

Usage:
    from rag_agent import ask
    print(ask("What backend technologies does the candidate know?", thread_id="user-1"))
"""
import os
import re
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_core.messages import AIMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from qdrant_client import QdrantClient
load_dotenv()
# ------------------------------------------------------------------ settings
COLLECTION = "info_data"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"          # must be the model used at ingest time (384 dims)
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")   # check console.groq.com/docs/models
TOP_K = 6
MIN_SCORE = 0.0                                  # raise (e.g. 0.35) to drop weak matches
MAX_RETRIES = 1                                  # query rewrites after a failed retrieval
HISTORY_TURNS = 6                                # past messages used to make the question standalone

_llm = None
_qdrant = None
_embedder = None


def get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        _llm = ChatGroq(model=GROQ_MODEL, temperature=0)     # reads GROQ_API_KEY
    return _llm


def get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        url = os.getenv("QDRANT_URL")
        if not url:
            raise RuntimeError("QDRANT_URL is not set")
        _qdrant = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"))
    return _qdrant


def get_embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(EMBED_MODEL)
    return _embedder


# ------------------------------------------------------------------ state
class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    query: str            # standalone / rewritten search query
    docs: list            # retrieved chunks
    relevant: bool
    retries: int


# ------------------------------------------------------------------ helpers
def _text(msg) -> str:
    c = msg.content
    return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))


def _question(state: State) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return _text(m)
    return ""


def _history(state: State) -> str:
    msgs = state["messages"][:-1][-HISTORY_TURNS:]
    return "\n".join(f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {_text(m)}" for m in msgs)


def make_citation(payload: dict) -> str:
    p1, p2 = payload.get("page_start"), payload.get("page_end")
    page = "" if not p1 else (f", p.{p1}" if p1 == p2 else f", pp.{p1}-{p2}")
    section = payload.get("section_path") or ""
    return f"{payload.get('source', 'unknown')}{page}" + (f" - {section}" if section else "")


def format_context(docs: list) -> str:
    return "\n\n".join(f"[{i}] ({d['citation']})\n{d['text']}" for i, d in enumerate(docs, 1))


# ------------------------------------------------------------------ nodes
def rewrite(state: State) -> dict:
    question = _question(state)
    prev_query = state.get("query")
    is_retry = bool(prev_query)                          # ask() resets query to "" for every new turn

    if not is_retry:                                     # first pass: make the question standalone
        history = _history(state)
        if not history:
            return {"query": question, "retries": 0}
        prompt = (
            "Rewrite the user's last message as a standalone search query, resolving pronouns and "
            "references using the conversation. Return only the query.\n\n"
            f"Conversation:\n{history}\n\nLast message: {question}"
        )
        new_query = _text(get_llm().invoke(prompt)).strip().strip('"') or question
        return {"query": new_query, "retries": 0}

    prompt = (                                           # retry: different keywords
        "The previous search query did not find relevant passages. Write a different search query "
        "for the same question, using alternative keywords or synonyms. Return only the query.\n\n"
        f"Question: {question}\nPrevious query: {prev_query}"
    )
    new_query = _text(get_llm().invoke(prompt)).strip().strip('"') or question
    return {"query": new_query, "retries": state.get("retries", 0) + 1}


def retrieve(state: State) -> dict:
    vec = next(iter(get_embedder().embed([state["query"]]))).tolist()
    points = get_qdrant().query_points(
        COLLECTION, query=vec, limit=TOP_K, with_payload=True, score_threshold=MIN_SCORE or None
    ).points
    docs = [
        {"text": p.payload.get("text", ""), "score": p.score, "citation": make_citation(p.payload), "payload": p.payload}
        for p in points
    ]
    return {"docs": docs}


def grade(state: State) -> dict:
    docs = state.get("docs", [])
    if not docs:
        return {"relevant": False}
    prompt = (
        "Decide whether the passages contain information that helps answer the question. "
        "Reply with exactly one word: yes or no.\n\n"
        f"Question: {_question(state)}\n\nPassages:\n{format_context(docs)}"
    )
    verdict = _text(get_llm().invoke(prompt)).strip().lower()
    return {"relevant": verdict.startswith("yes")}


def generate(state: State) -> dict:
    docs = state["docs"]
    system = (
        "You answer questions using ONLY the numbered context passages provided.\n"
        "- If the context does not contain the answer, say you could not find it in the documents.\n"
        "- Cite the passages you use inline with their numbers, like [1] or [2][3].\n"
        "- Never cite a number that is not in the context. Do not invent facts.\n"
        "- Keep tables and code from the context intact when you quote them."
    )
    history = _history(state)
    user = (
        (f"Conversation so far:\n{history}\n\n" if history else "")
        + f"Context:\n{format_context(docs)}\n\nQuestion: {_question(state)}"
    )
    answer = _text(get_llm().invoke([("system", system), ("human", user)])).strip()

    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(docs)})
    if cited:
        answer += "\n\nSources:\n" + "\n".join(f"[{n}] {docs[n - 1]['citation']}" for n in cited)
    return {"messages": [AIMessage(content=answer)]}


def no_answer(state: State) -> dict:
    return {"messages": [AIMessage(content="I could not find relevant information about that in the documents.")]}


# ------------------------------------------------------------------ graph
def _route_after_grade(state: State) -> str:
    if state.get("relevant"):
        return "generate"
    return "rewrite" if state.get("retries", 0) < MAX_RETRIES else "no_answer"


def build_graph():
    g = StateGraph(State)
    g.add_node("rewrite", rewrite)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("generate", generate)
    g.add_node("no_answer", no_answer)

    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", _route_after_grade, ["generate", "rewrite", "no_answer"])
    g.add_edge("generate", END)
    g.add_edge("no_answer", END)
    return g.compile(checkpointer=MemorySaver())       # MemorySaver = in-process chat memory


_graph = None


def _run(question: str, thread_id: str) -> dict:
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph.invoke(
        {"messages": [HumanMessage(content=question)], "query": "", "retries": 0, "docs": [], "relevant": False},
        config={"configurable": {"thread_id": thread_id}},
    )


def ask(question: str, thread_id: str = "default") -> str:
    """Ask a question. Reuse the same thread_id to keep the conversation memory."""
    return _text(_run(question, thread_id)["messages"][-1])


def ask_detailed(question: str, thread_id: str = "default") -> dict:
    """Like ask(), but returns the answer text and the cited sources separately (for a UI)."""
    result = _run(question, thread_id)
    full = _text(result["messages"][-1])
    answer = full.split("\n\nSources:\n")[0]
    docs = result.get("docs", [])
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(docs)})
    sources = [
        {"n": n, "citation": docs[n - 1]["citation"], "text": docs[n - 1]["text"], "score": docs[n - 1]["score"]}
        for n in cited
    ]
    return {"answer": answer, "sources": sources, "retrieved": len(docs), "relevant": result.get("relevant", False)}