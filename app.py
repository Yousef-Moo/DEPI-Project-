"""
AI Lecture & Document Assistant - Streamlit front-end for the RAG pipeline.

Run from the project root:
    streamlit run app.py

What this file adds on top of the (unchanged) backend in ``rag_pipeline.py`` / ``embeddings/``:

* multi-session chat history (``+ New Chat``, switch, delete, auto-titles)
* session-scoped PDF uploads: parsed with PyMuPDF, chunked with the same logic as
  ``document_processing.ipynb`` and embedded in memory with the already-loaded
  ``all-MiniLM-L6-v2`` model. They are NEVER written to ChromaDB and never leave their chat.
* a combined retrieval step (default ChromaDB collection + the chat's uploads) whose output is
  passed to ``rag_pipeline.answer_question(chunks=...)`` so generation, abstention and
  ``[filename, Page N]`` citation verification are exactly the project's own.
* a 3-tab workspace: Chat & Q&A, Evaluation & Benchmarks (reads ``results/``), Knowledge Base.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import unicodedata
import uuid
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from rag_pipeline import (
    CHUNKS_FILE,
    GEMINI_MODEL,
    PDF_DIR,
    PROJECT_ROOT,
    _load_retriever,  # gives access to the already-loaded SentenceTransformer (no 2nd load)
    answer_question,
    derive_section,
    extract_citations,
    get_retriever_info,
    have_api_key,
    retrieve,
)

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
RESULTS_DIR = PROJECT_ROOT / "results"

APP_DEFAULT_TOP_K = 8  # k8 was the configuration selected by tuning_comparison.py
CHUNK_SIZE = 1000  # same values as document_processing.ipynb
CHUNK_OVERLAP = 200

SCOPE_ALL = "All documents"
SCOPE_UPLOADS = "Uploaded PDFs only"

STARTERS = [
    ("🧠", "What is the Markov assumption in language models?", "Lecture 3 · Language models"),
    ("🔤", "What is the difference between lemmatization and stemming?", "Lecture 2 · Text processing"),
    ("🧮", "How does the Skip-gram model learn word embeddings?", "Lecture 7 · Word2vec"),
    ("🤖", "What is hallucination in large language models?", "Lecture 10 · Transformers & LLMs"),
    ("🔍", "What are transformers, and what mechanism do they use?", "Lecture 10 · Transformers & LLMs"),
    ("🧪", "Who won the FIFA World Cup in 2022?", "Abstention test · this is NOT in the documents"),
]

METRIC_COLORS = {
    "Hit Rate": "#6366f1",
    "Recall": "#10b981",
    "Precision": "#f59e0b",
    "MRR": "#ef4444",
}

# --------------------------------------------------------------------------------------
# Custom CSS
# --------------------------------------------------------------------------------------
CUSTOM_CSS = """
:root {
  --acc: #6366f1; --acc2: #8b5cf6; --acc-soft: rgba(99,102,241,.14);
  --line: rgba(128,128,128,.28); --card: rgba(128,128,128,.07);
}
/* hide default Streamlit clutter */
#MainMenu, footer, .stDeployButton, [data-testid="stDeployButton"] { visibility: hidden; display: none; }
header[data-testid="stHeader"] { background: transparent; }

/* spacing */
.block-container { padding-top: 2rem; padding-bottom: 6rem; max-width: 1100px; }
[data-testid="stSidebarUserContent"] { padding-top: 1rem; }
.stButton > button { width: 100%; }
button[data-baseweb="tab"] { font-weight: 600; }
[data-testid="stExpander"] { border-radius: 12px; border: 1px solid var(--line); }

/* sidebar */
.brand { font-size: 1.15rem; margin-bottom: .6rem; }
.side-label { font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; opacity: .6;
  margin: 1.1rem 0 .3rem; font-weight: 600; }
.side-card { border: 1px solid var(--line); background: var(--card); border-radius: 12px;
  padding: .7rem .85rem; font-size: .84rem; line-height: 1.55; }
.st-key-new_chat button { background: linear-gradient(135deg, var(--acc), var(--acc2)); color: #fff;
  border: none; font-weight: 600; padding: .65rem 1rem; border-radius: 12px;
  box-shadow: 0 4px 14px rgba(99,102,241,.35); }
.st-key-new_chat button:hover { filter: brightness(1.08); color: #fff; }
.st-key-new_chat button p { color: #fff; font-weight: 600; }
.st-key-chat_list button { justify-content: flex-start; text-align: left; border-radius: 10px;
  border: 1px solid transparent; background: transparent; color: inherit; padding: .3rem .6rem;
  min-height: 2.2rem; box-shadow: none; }
.st-key-chat_list button:hover { background: var(--card); border-color: var(--line); color: inherit; }
.st-key-chat_list button[data-testid="stBaseButton-primary"], .st-key-chat_list button[kind="primary"] {
  background: var(--acc-soft); border-color: rgba(99,102,241,.45); color: inherit; }
.st-key-chat_list button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  font-size: .9rem; color: inherit; }

/* welcome screen */
.welcome { text-align: center; padding: 2.2rem 1rem 1.2rem; }
.welcome .emoji { font-size: 2.6rem; }
.welcome h1 { font-size: 2rem; font-weight: 700; margin: .3rem 0 .5rem; padding: 0; }
.welcome p { max-width: 660px; margin: 0 auto; opacity: .75; line-height: 1.6; }
.st-key-starters button { min-height: 84px; justify-content: flex-start; text-align: left;
  border-radius: 14px; border: 1px solid var(--line); background: var(--card);
  padding: .9rem 1.1rem; transition: all .15s ease; }
.st-key-starters button:hover { border-color: var(--acc); background: var(--acc-soft);
  transform: translateY(-1px); }
.st-key-starters button p { text-align: left; font-size: .95rem; }
.st-key-starter_5 button { border-style: dashed; border-color: rgba(245,158,11,.65); }
.st-key-starter_5 button:hover { border-color: #f59e0b; background: rgba(245,158,11,.12); }

/* citation badges */
.cite { display: inline-block; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .78rem;
  padding: 1px 8px; margin: 0 2px; border-radius: 999px; background: var(--acc-soft); color: #6366f1;
  border: 1px solid rgba(99,102,241,.35); white-space: nowrap; }
.cite-bad { background: rgba(239,68,68,.12); color: #ef4444; border-color: rgba(239,68,68,.4); }

/* abstention callout */
.abstain { border: 1px solid rgba(245,158,11,.55); background: rgba(245,158,11,.10);
  border-radius: 12px; padding: .9rem 1.1rem; }
.abstain-title { font-weight: 700; margin-bottom: .25rem; }
.abstain-note { font-size: .82rem; opacity: .7; margin-top: .35rem; }

/* metadata + source evidence */
.meta { font-size: .78rem; opacity: .65; margin: .55rem 0 .2rem; }
.src-head { display: flex; flex-wrap: wrap; gap: .45rem; align-items: center; margin: .35rem 0 .2rem;
  font-size: .85rem; }
.src-badge { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .78rem; padding: 1px 8px;
  border-radius: 999px; background: var(--acc-soft); border: 1px solid rgba(99,102,241,.35); }
.src-upload { background: rgba(16,185,129,.12); border-color: rgba(16,185,129,.45); }
.src-chip { font-size: .75rem; padding: 1px 8px; border-radius: 999px; border: 1px solid var(--line);
  background: var(--card); }
.src-cited { background: rgba(16,185,129,.14); border-color: rgba(16,185,129,.5); }
.sim-bar { height: 5px; border-radius: 99px; background: var(--line); overflow: hidden; margin: .2rem 0 .3rem; }
.sim-bar > span { display: block; height: 100%; background: linear-gradient(90deg, var(--acc), var(--acc2)); }
.src-meta { font-size: .75rem; opacity: .65; margin-bottom: .3rem; }

/* KPI cards */
.kpi { border: 1px solid var(--line); background: var(--card); border-radius: 14px; padding: 1rem 1.1rem; }
.kpi-label { font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; opacity: .65;
  font-weight: 600; }
.kpi-value { font-size: 2rem; font-weight: 700; line-height: 1.25; margin: .2rem 0;
  background: linear-gradient(135deg, var(--acc), var(--acc2)); -webkit-background-clip: text;
  background-clip: text; color: transparent; }
.kpi-sub { font-size: .78rem; opacity: .6; }
"""


# --------------------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model and vector store…")
def load_system() -> dict:
    return get_retriever_info()


@st.cache_resource(show_spinner=False)
def get_embedder():
    """The SentenceTransformer (all-MiniLM-L6-v2) already loaded by embeddings/retrieval.py."""
    return _load_retriever().model


@st.cache_data
def default_kb_stats() -> dict[str, dict[str, int]]:
    """Per default PDF: number of chunks and number of pages that produced text."""
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    stats: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        entry = stats.setdefault(chunk["source"], {"chunks": 0, "pages": set()})
        entry["chunks"] += 1
        entry["pages"].update(chunk["page_numbers"])
    return {src: {"chunks": e["chunks"], "pages": len(e["pages"])} for src, e in stats.items()}


def default_pdf_names() -> list[str]:
    stats = default_kb_stats()
    return sorted(p.name for p in PDF_DIR.glob("*.pdf")) or sorted(stats)


# --------------------------------------------------------------------------------------
# PDF parsing + chunking for uploads (mirrors document_processing.ipynb)
# --------------------------------------------------------------------------------------
def split_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Word-boundary splitter with overlap - identical to the notebook's ``split_text``."""
    words = text.split()
    chunks: list[str] = []
    current_chunk: list[str] = []
    current_length = 0

    for word in words:
        word_length = len(word) + 1

        if current_length + word_length > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))

            overlap_words: list[str] = []
            overlap_length = 0
            for previous_word in reversed(current_chunk):
                if overlap_length + len(previous_word) + 1 > chunk_overlap:
                    break
                overlap_words.insert(0, previous_word)
                overlap_length += len(previous_word) + 1

            current_chunk = overlap_words
            current_length = sum(len(w) + 1 for w in current_chunk)

        current_chunk.append(word)
        current_length += word_length

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def clean_page_text(text: str) -> str:
    """Whitespace clean-up used in the notebook (spaces/tabs, line edges, blank-line runs)."""
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf_bytes(data: bytes) -> list[tuple[int, str]]:
    """Extract (page_number, text) per page with PyMuPDF, keeping 1-based page numbers."""
    try:
        import pymupdf  # PyMuPDF >= 1.24
    except ImportError:  # pragma: no cover - older installs
        import fitz as pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        if getattr(doc, "needs_pass", False):
            raise ValueError("the PDF is password-protected")
        return [(number, page.get_text()) for number, page in enumerate(doc, start=1)]
    finally:
        doc.close()


def pages_to_chunks(pages: list[tuple[int, str]], source: str, id_prefix: str) -> list[dict[str, Any]]:
    """
    Page texts -> chunk dicts, following the project's Stage-1 logic:
    clean whitespace -> drop the trailing page number / running footer -> split_text(1000, 200)
    per page (so every chunk keeps exactly one page number) -> NFKC normalisation.
    """
    cleaned = [(number, clean_page_text(text)) for number, text in pages]

    def body_lines(number: int, text: str) -> list[str]:
        lines = text.splitlines()
        while lines and not lines[-1].strip():
            lines.pop()
        if lines and lines[-1].strip() == str(number):  # trailing page number
            lines.pop()
        return lines

    # Running footer (the notebook removes the lecture title "Natural Language Processing"):
    # generalised to "a short last line that repeats on most pages".
    last_lines = [lines[-1].strip() for number, text in cleaned if (lines := body_lines(number, text))]
    footer = None
    if len(cleaned) >= 3 and last_lines:
        candidate, count = Counter(last_lines).most_common(1)[0]
        if count >= max(3, 0.6 * len(cleaned)) and len(candidate) <= 80:
            footer = candidate

    chunks: list[dict[str, Any]] = []
    for number, text in cleaned:
        lines = body_lines(number, text)
        if footer and lines and lines[-1].strip() == footer:
            lines.pop()
        body = "\n".join(lines).strip()
        for piece in split_text(body):
            chunks.append(
                {
                    "chunk_id": f"{id_prefix}-{len(chunks) + 1}",
                    "source": source,
                    "pages": [number],
                    "text": unicodedata.normalize("NFKC", piece),
                }
            )
    return chunks


def unique_display_name(original: str, taken: set[str]) -> str:
    """
    Name used in citations. The pipeline's citation regex only accepts [\\w.-] characters, so spaces and
    other symbols are replaced; collisions with lecture PDFs / other uploads get a numeric suffix so a
    citation can never be ambiguous.
    """
    base = re.sub(r"[^\w\-.]+", "_", original.rsplit("/", 1)[-1])
    base = re.sub(r"_+(\.pdf)$", r"\1", base, flags=re.IGNORECASE).strip("._") or "document"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    stem, name, i = base[:-4], base, 2
    while name.lower() in taken:
        name = f"{stem}-{i}.pdf"
        i += 1
    return name


def embed_texts(model: Any, texts: list[str]) -> np.ndarray:
    """Same settings as embeddings/generate_embeddings.py (normalised -> dot product = cosine)."""
    vectors = model.encode(
        texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
    )
    return np.asarray(vectors, dtype=np.float32)


def add_uploads(session: dict, uploaded_files: list[Any], model: Any) -> list[tuple[str, str]]:
    """Parse + embed uploaded PDFs into ``session['uploads']``. Returns (level, message) notes."""
    notes: list[tuple[str, str]] = []
    taken = {n.lower() for n in default_pdf_names()} | {u["name"].lower() for u in session["uploads"].values()}
    for file in uploaded_files:
        data = file.getvalue()
        digest = hashlib.sha1(data).hexdigest()
        if digest in session["uploads"]:
            notes.append(("info", f"`{file.name}` is already attached to this chat."))
            continue
        try:
            pages = parse_pdf_bytes(data)
            name = unique_display_name(file.name, taken)
            chunks = pages_to_chunks(pages, name, id_prefix=digest[:6])
            if not chunks:
                notes.append(
                    ("warning", f"`{file.name}` has no extractable text (scanned PDF?). OCR is not supported.")
                )
                continue
            for pos, chunk in enumerate(chunks):
                chunk["_file"], chunk["_pos"] = digest, pos
            embeddings = embed_texts(model, [c["text"] for c in chunks])
        except Exception as exc:  # noqa: BLE001
            notes.append(("error", f"Could not read `{file.name}`: {exc}"))
            continue
        session["uploads"][digest] = {
            "name": name,
            "original_name": file.name,
            "size": len(data),
            "pages": len(pages),
            "chunks": chunks,
            "emb": embeddings,
        }
        taken.add(name.lower())
        note = f"Attached `{name}` · {len(pages)} pages · {len(chunks)} chunks."
        if name != file.name:
            note += f" (cited as `{name}`)"
        notes.append(("success", note))
    return notes


# --------------------------------------------------------------------------------------
# Retrieval over default KB + session uploads
# --------------------------------------------------------------------------------------
def to_context_chunk(base: dict[str, Any], similarity: float | None, origin: str) -> dict[str, Any]:
    """Build a chunk with exactly the fields rag_pipeline's chunks have (+ ``kb`` marker)."""
    return {
        "rank": 0,
        "chunk_id": base["chunk_id"],
        "source": base["source"],
        "pages": base["pages"],
        "page_label": str(base["pages"][0]) if base["pages"] else "?",
        "section": derive_section(base["text"]),
        "text": base["text"],
        "distance": None if similarity is None else round(1.0 - similarity, 4),
        "similarity": None if similarity is None else round(similarity, 4),
        "origin": origin,
        "kb": "upload",
        "_file": base["_file"],
        "_pos": base["_pos"],
    }


def search_uploads(session: dict, query_vector: np.ndarray, top_k: int) -> list[dict[str, Any]]:
    entries = list(session["uploads"].values())
    if not entries:
        return []
    matrix = np.vstack([e["emb"] for e in entries])
    flat = [c for e in entries for c in e["chunks"]]
    sims = matrix @ query_vector
    order = np.argsort(-sims)[:top_k]
    return [to_context_chunk(flat[i], float(sims[i]), "retrieval") for i in order]


def _is_adjacent(a: dict[str, Any], b: dict[str, Any], window: int) -> bool:
    try:  # default chunk ids are sequential integers within a PDF
        return a["source"] == b["source"] and abs(int(a["chunk_id"]) - int(b["chunk_id"])) <= window
    except (TypeError, ValueError):
        return False


def build_context(
    question: str, top_k: int, window: int, scope: str, session: dict, model: Any
) -> list[dict[str, Any]]:
    """
    Top-k chunks (cosine similarity, same scale for both sources) from the default ChromaDB
    collection and/or the chat's uploaded PDFs, plus optional +/-window neighbouring chunks of the hits.
    """
    pool: list[dict[str, Any]] = []
    default_neighbors: list[dict[str, Any]] = []
    if scope == SCOPE_ALL:
        for chunk in retrieve(question, top_k=top_k, neighbor_window=window):
            chunk["kb"] = "default"
            (pool if chunk["origin"] == "retrieval" else default_neighbors).append(chunk)
    if session["uploads"]:
        query_vector = embed_texts(model, [question])[0]
        pool.extend(search_uploads(session, query_vector, top_k))

    pool.sort(key=lambda c: c["similarity"], reverse=True)
    hits = pool[:top_k]

    neighbors: list[dict[str, Any]] = []
    if window > 0:
        seen = {c["chunk_id"] for c in hits}
        kept_default = [c for c in hits if c["kb"] == "default"]
        for cand in default_neighbors:
            if cand["chunk_id"] not in seen and any(_is_adjacent(cand, h, window) for h in kept_default):
                seen.add(cand["chunk_id"])
                neighbors.append(cand)
        for hit in (c for c in hits if c["kb"] == "upload"):
            entry = session["uploads"].get(hit["_file"])
            if not entry:
                continue
            for offset in range(-window, window + 1):
                j = hit["_pos"] + offset
                if offset == 0 or not 0 <= j < len(entry["chunks"]):
                    continue
                base = entry["chunks"][j]
                if base["chunk_id"] in seen:
                    continue
                seen.add(base["chunk_id"])
                neighbors.append(to_context_chunk(base, None, "neighbor"))

    chunks = hits + neighbors
    for rank, chunk in enumerate(chunks, start=1):
        chunk["rank"] = rank
    return chunks


# --------------------------------------------------------------------------------------
# Chat sessions
# --------------------------------------------------------------------------------------
def new_session_dict() -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex[:8],
        "title": "New chat",
        "created": time.time(),
        "messages": [],  # {"role": "user", "content": str} | {"role": "assistant", "result": dict}
        "uploads": {},  # sha1 -> {name, original_name, size, pages, chunks, emb}  (this chat only!)
        "uploader_nonce": 0,
    }


def init_state() -> None:
    if "sessions" not in st.session_state:
        st.session_state.sessions = {}
    if st.session_state.get("active_id") not in st.session_state.sessions:
        session = new_session_dict()
        st.session_state.sessions[session["id"]] = session
        st.session_state.active_id = session["id"]


def active_session() -> dict[str, Any]:
    return st.session_state.sessions[st.session_state.active_id]


def make_title(text: str, max_words: int = 6, max_chars: int = 34) -> str:
    """Title from the first few words of the first user message."""
    text = re.sub(r"[`*_~\[\]$#>]", "", text)  # keep markdown characters out of the button label
    words = text.split()
    title = " ".join(words[:max_words]) or "New chat"
    truncated = len(words) > max_words
    if len(title) > max_chars:
        title = title[:max_chars].rsplit(" ", 1)[0].rstrip()
        truncated = True
    return title + ("…" if truncated else "")


def cb_new_chat() -> None:
    session = active_session()
    if not session["messages"] and not session["uploads"]:
        return  # already on a clean chat
    fresh = new_session_dict()  # clean: default lecture notes only, no uploads carried over
    st.session_state.sessions[fresh["id"]] = fresh
    st.session_state.active_id = fresh["id"]
    st.session_state.pop("pending_question", None)


def cb_select(session_id: str) -> None:
    if session_id in st.session_state.sessions:
        st.session_state.active_id = session_id
        st.session_state.pop("pending_question", None)


def cb_delete(session_id: str) -> None:
    st.session_state.sessions.pop(session_id, None)
    for key in [k for k in st.session_state.keys() if str(k).endswith(f"_{session_id}") or f"_{session_id}_" in str(k)]:
        del st.session_state[key]  # widget state (uploader / scope) of the deleted chat
    if st.session_state.get("active_id") == session_id:
        remaining = sorted(st.session_state.sessions.values(), key=lambda s: s["created"], reverse=True)
        if remaining:
            st.session_state.active_id = remaining[0]["id"]
        else:
            fresh = new_session_dict()
            st.session_state.sessions[fresh["id"]] = fresh
            st.session_state.active_id = fresh["id"]


def cb_remove_upload(session_id: str, digest: str) -> None:
    session = st.session_state.sessions.get(session_id)
    if session:
        session["uploads"].pop(digest, None)


def cb_start(question: str) -> None:
    st.session_state.pending_question = question


# --------------------------------------------------------------------------------------
# Rendering helpers (chat)
# --------------------------------------------------------------------------------------
_CITE_BRACKET = re.compile(r"\[[^\[\]]*\.pdf[^\[\]]*\]", re.IGNORECASE)


def answer_to_html(answer: str, chunks: list[dict[str, Any]]) -> str:
    """Escape the answer, then turn each ``[file.pdf, Page N]`` into a badge (red if it was not retrieved)."""
    safe = html.escape(answer, quote=False)

    def badge(match: re.Match) -> str:
        cites = extract_citations(html.unescape(match.group(0)), chunks)
        ok = bool(cites) and all(c["valid"] for c in cites)
        label = match.group(0).replace("_", "&#95;")  # keep markdown from reading '_' as emphasis
        return f'<span class="{"cite" if ok else "cite cite-bad"}">{label}</span>'

    return _CITE_BRACKET.sub(badge, safe)


def show_code(text: str) -> None:
    try:
        st.code(text, language=None, wrap_lines=True)
    except TypeError:  # older Streamlit without wrap_lines
        st.code(text, language=None)


def render_sources(result: dict[str, Any]) -> None:
    chunks = result["retrieved_chunks"]
    cited = {(c["source"], c["page"]) for c in result["citations"] if c["valid"]}
    n_up = sum(1 for c in chunks if c.get("kb") == "upload")
    suffix = f" · {n_up} from uploaded PDFs" if n_up else ""
    with st.expander(f"📎 Source evidence ({len(chunks)} chunks{suffix})"):
        if result["citations"]:
            bad = [c["label"] for c in result["citations"] if not c["valid"]]
            if bad:
                st.warning("Citation(s) not found among the retrieved chunks: " + ", ".join(bad))
            else:
                st.success(f"All {len(result['citations'])} citation(s) match retrieved chunks.")
        for chunk in chunks:
            is_cited = any((chunk["source"], p) in cited for p in chunk["pages"])
            sim = chunk["similarity"]
            sim_txt = "—" if sim is None else f"{sim:.3f}"
            bar_width = 0 if sim is None else max(0, min(100, round(sim * 100)))
            is_upload = chunk.get("kb") == "upload"
            origin = "neighbouring chunk" if chunk["origin"] == "neighbor" else "search hit"
            cited_chip = '<span class="src-chip src-cited">✅ cited</span>' if is_cited else ""
            upload_cls = " src-upload" if is_upload else ""
            icon = "📎" if is_upload else "📚"
            source_name = html.escape(chunk["source"])
            page_label = html.escape(str(chunk["page_label"]))
            section = html.escape(chunk["section"] or "—")
            chunk_id = html.escape(str(chunk["chunk_id"]))
            st.markdown(
                '<div class="src-head">'
                f'<b>#{chunk["rank"]}</b>'
                f'<span class="src-badge{upload_cls}">{icon} {source_name}</span>'
                f'<span class="src-chip">Page {page_label}</span>'
                f'<span class="src-chip">cosine similarity {sim_txt}</span>'
                f"{cited_chip}</div>"
                f'<div class="sim-bar"><span style="width:{bar_width}%"></span></div>'
                f'<div class="src-meta">Chunk ID {chunk_id} · {origin} · Section: {section}</div>',
                unsafe_allow_html=True,
            )
            show_code(chunk["text"])


def render_result(result: dict[str, Any]) -> None:
    if result["abstained"]:
        st.markdown(
            '<div class="abstain"><div class="abstain-title">🚫 Not found in the documents</div>'
            f'<div>{html.escape(result["answer"])}</div>'
            '<div class="abstain-note">The retrieved passages did not contain enough evidence, '
            "so the assistant abstained instead of guessing.</div></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(answer_to_html(result["answer"], result["retrieved_chunks"]), unsafe_allow_html=True)
    scope = result.get("scope", SCOPE_ALL)
    n_up = result.get("n_upload_docs", 0)
    docs = f"{scope}" + (f" (+{n_up} uploaded)" if n_up and scope == SCOPE_ALL else "")
    st.markdown(
        f'<div class="meta">🤖 {html.escape(str(result["model"]))} · ⏱ {result["latency_s"]}s · '
        f'top_k={result["top_k"]} · 📂 {html.escape(docs)}</div>',
        unsafe_allow_html=True,
    )
    render_sources(result)


def render_welcome(n_default: int, n_uploads: int) -> None:
    if n_uploads:
        extra = f" and your {n_uploads} attached PDF(s)"
    else:
        extra = " — or attach your own PDFs from the sidebar"
    st.markdown(
        '<div class="welcome"><div class="emoji">🎓</div>'
        "<h1>Welcome to your AI Lecture &amp; Document Assistant</h1>"
        f"<p>Ask questions about the {n_default} NLP lecture PDFs{extra}. "
        'Answers use only the retrieved passages and cite them as <span class="cite">[file.pdf, Page N]</span>; '
        "if the documents don’t contain the answer, the assistant says so.</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
    with st.container(key="starters"):
        columns = st.columns(2)
        for i, (icon, text, hint) in enumerate(STARTERS):
            columns[i % 2].button(
                f"{icon}  {text}", key=f"starter_{i}", help=hint, on_click=cb_start, args=(text,)
            )


# --------------------------------------------------------------------------------------
# Evaluation tab helpers (reads the real files in results/)
# --------------------------------------------------------------------------------------
def read_csv(name: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return None


def read_text(name: str) -> str | None:
    path = RESULTS_DIR / name
    return path.read_text(encoding="utf-8") if path.exists() else None


def _md_block_to_df(block: list[str]) -> pd.DataFrame | None:
    rows = []
    for line in block:
        cells = [c.strip() for c in line.strip().strip("|").replace("\\|", "\x00").split("|")]
        rows.append([c.replace("\x00", "|") for c in cells])
    if len(rows) < 2:
        return None
    header, body = rows[0], rows[1:]
    if body and all(re.fullmatch(r":?-{2,}:?", c) or not c for c in body[0]):
        body = body[1:]
    if not body:
        return None
    df = pd.DataFrame([r + [""] * (len(header) - len(r)) for r in body], columns=header)
    df = df.iloc[:, : len(header)]
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().all():
            df[col] = converted
    return df


def parse_md_tables(text: str) -> list[dict[str, Any]]:
    """Every Markdown table in ``text`` with the heading / bold label that precedes it."""
    tables: list[dict[str, Any]] = []
    heading = label = ""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        head = re.match(r"^#{1,6}\s+(.*)", stripped)
        bold = re.match(r"^\*\*(.+?)\*\*(.*)$", stripped)
        if head:
            heading = label = head.group(1).strip()
            i += 1
        elif stripped.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            df = _md_block_to_df(block)
            if df is not None:
                tables.append({"heading": heading, "label": label, "df": df})
        elif bold:
            label = (bold.group(1) + bold.group(2)).strip()
            i += 1
        else:
            i += 1
    return tables


def find_table(tables, has=(), lacks=(), heading_has: str | None = None) -> pd.DataFrame | None:
    for t in tables:
        cols = list(t["df"].columns)
        if all(c in cols for c in has) and not any(c in cols for c in lacks):
            if heading_has is None or heading_has.lower() in t["heading"].lower():
                return t["df"]
    return None


def fmt_df(df: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    """String-format numeric columns (integer columns as ints, float columns with ``decimals``)."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_integer_dtype(out[col]):
            out[col] = out[col].map(lambda v: f"{int(v)}")
        elif pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda v: f"{v:.{decimals}f}")
    return out


def show_df(df: pd.DataFrame) -> None:
    """st.dataframe stretched to the container, tolerant of Streamlit API renames across versions."""
    for kwargs in ({"width": "stretch"}, {"use_container_width": True}, {}):
        try:
            st.dataframe(df, hide_index=True, **kwargs)
            return
        except Exception:  # noqa: BLE001
            continue


def metric_bars(wide: pd.DataFrame) -> None:
    colors = [METRIC_COLORS.get(c, "#64748b") for c in wide.columns]
    for kwargs in ({"stack": False, "color": colors}, {"color": colors}, {}):
        try:
            st.bar_chart(wide, height=340, **kwargs)
            return
        except Exception:  # noqa: BLE001
            continue


def kpi_card(label: str, value: str, sub: str) -> str:
    return (
        f'<div class="kpi"><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div><div class="kpi-sub">{html.escape(sub)}</div></div>'
    )


def gen_lookup(gen: pd.DataFrame | None, metric: str) -> tuple[float | None, int | None]:
    if gen is None or "Metric" not in gen:
        return None, None
    row = gen[gen["Metric"] == metric]
    if row.empty:
        return None, None
    n = row["n"].iloc[0] if "n" in row else None
    return float(row["Value"].iloc[0]), (int(n) if pd.notna(n) else None)


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def render_eval_tab() -> None:
    st.subheader("Evaluation & benchmarks")
    retrieval = read_csv("retrieval_metrics.csv")
    generation = read_csv("generation_metrics.csv")
    tuning_md = read_text("tuning_summary.md")
    if retrieval is None and generation is None and tuning_md is None:
        st.info(
            f"No result files found in `{RESULTS_DIR.name}/`. Run `python evaluate_rag.py` and "
            "`python tuning_comparison.py` first."
        )
        return

    gen_md = read_text("generation_metrics.md") or ""
    model_line = next((ln.strip() for ln in gen_md.splitlines() if ln.startswith("Model:")), "")
    st.caption(
        "Everything below is read live from the files in `results/` produced by `evaluate_rag.py` and "
        "`tuning_comparison.py`." + (f" {model_line}" if model_line else "")
    )

    # ---- KPI cards -------------------------------------------------------------------
    hit5 = n_ret = None
    if retrieval is not None and {"k", "Hit Rate@k"} <= set(retrieval.columns):
        row = retrieval[retrieval["k"] == 5]
        if not row.empty:
            hit5 = float(row["Hit Rate@k"].iloc[0])
            n_ret = int(row["n"].iloc[0]) if "n" in row else None
    correct, n_correct = gen_lookup(generation, "Answer correctness (LLM judge)")
    abst, n_abst = gen_lookup(generation, "Abstention accuracy (unanswerable)")
    abst_all, n_abst_all = gen_lookup(generation, "Overall abstention accuracy")
    halluc, n_halluc = gen_lookup(generation, "Hallucinated-answer rate")

    cols = st.columns(4)
    cards = [
        ("Hit Rate@5", pct(hit5), f"answerable questions · n={n_ret}" if n_ret else "retrieval"),
        ("Answer Correctness", pct(correct), f"LLM judge · n={n_correct}" if n_correct else "LLM judge"),
        (
            "Abstention Accuracy",
            pct(abst),
            f"unanswerable Qs · n={n_abst} · overall {pct(abst_all)}" if n_abst else "unanswerable Qs",
        ),
        (
            "Hallucination Rate",
            pct(halluc),
            f"answers with ≥1 unsupported claim · n={n_halluc}" if n_halluc else "unsupported claims",
        ),
    ]
    for col, (label, value, sub) in zip(cols, cards):
        col.markdown(kpi_card(label, value, sub), unsafe_allow_html=True)
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)

    tab_ret, tab_gen, tab_tune, tab_q = st.tabs(
        ["🔎 Retrieval (k = 1, 3, 5)", "✍️ Generation", "🎛️ Tuning (k3 / k5 / k8)", "🧾 Per question"]
    )

    # ---- Retrieval vs k --------------------------------------------------------------
    with tab_ret:
        if retrieval is None:
            st.info("`results/retrieval_metrics.csv` not found.")
        else:
            wide = retrieval.rename(columns={"Hit Rate@k": "Hit Rate", "Recall@k": "Recall", "Precision@k": "Precision"})
            metrics = [m for m in ("Hit Rate", "Recall", "Precision", "MRR") if m in wide.columns]
            chosen = st.multiselect("Metrics to plot", metrics, default=metrics, key="ret_metrics")
            if chosen:
                metric_bars(wide.assign(k=wide["k"].map(lambda v: f"k={int(v)}")).set_index("k")[chosen])
            else:
                st.info("Select at least one metric.")
            st.caption(
                "Computed on answerable questions only. Recall@k and Hit Rate@k can only grow with k, "
                "while Precision@k drops - MRR rewards ranking the first relevant chunk high."
            )
            show_df(fmt_df(retrieval.rename(columns={"n": "n (questions)"})))

    # ---- Generation ------------------------------------------------------------------
    with tab_gen:
        if generation is None:
            st.info("`results/generation_metrics.csv` not found.")
        else:
            table = generation.copy()

            def fmt_value(row: pd.Series) -> str:
                name, value = row["Metric"], float(row["Value"])
                if name == "Questions evaluated":
                    return f"{int(value)}"
                if "similarity" in name.lower():
                    return f"{value:.3f}"
                return f"{value * 100:.1f}%"

            table["Value"] = table.apply(fmt_value, axis=1)
            show_df(table)
            st.caption(
                "The judge is the same model family as the generator, which can make it lenient - treat "
                "LLM-judge numbers as approximate."
            )

    # ---- Tuning ----------------------------------------------------------------------
    with tab_tune:
        if tuning_md is None:
            st.info("`results/tuning_summary.md` not found.")
        else:
            tables = parse_md_tables(tuning_md)
            validation = find_table(tables, has=("Config", "top_k", "MRR"))
            test = find_table(tables, has=("Config", "MRR", "n"), lacks=("top_k",))
            test_gen = find_table(tables, has=("Metric", "Value", "n"))
            split_line = next((ln[2:].strip() for ln in tuning_md.splitlines() if ln.startswith("- Split:")), "")
            selected = re.search(r"\*\*Selected configuration:\*\*\s*`([^`]+)`\s*\(([^)]*)\)", tuning_md)
            if split_line:
                st.caption(split_line.replace("`", ""))
            if selected:
                st.success(f"Selected configuration: **{selected.group(1)}** ({selected.group(2)})")

            source = st.radio(
                "Compare on",
                ["Validation set (all configurations)", "Held-out test set (winner vs baseline)"],
                horizontal=True,
                key="tune_source",
            )
            frame = validation if source.startswith("Validation") else test
            if frame is None:
                st.info("That table was not found in `tuning_summary.md`.")
            else:
                metrics = [m for m in ("Hit Rate", "Recall", "Precision", "MRR") if m in frame.columns]
                chosen = st.multiselect("Metrics to plot", metrics, default=metrics, key="tune_metrics")
                if chosen:
                    metric_bars(frame.set_index("Config")[chosen])
                else:
                    st.info("Select at least one metric.")
                show_df(fmt_df(frame))
            st.caption(
                "Larger k raises Recall/Hit Rate by construction, so configurations are ranked by MRR "
                "(ties → recall → smaller context). With only 11–18 questions per split, small differences are noise."
            )
            if test_gen is not None:
                st.markdown("**End-to-end generation on the held-out test set**")
                show_df(fmt_df(test_gen))
            failures = [
                t for t in tables
                if "failure" in t["heading"].lower() and "Failure category" not in t["df"].columns
            ]
            if failures:
                with st.expander(f"Auto-collected failure cases ({len(failures)} tables)"):
                    for t in failures:
                        st.markdown(f"**{t['label']}**")
                        show_df(t["df"])

    # ---- Per question ----------------------------------------------------------------
    with tab_q:
        per_question = read_csv("per_question_results.csv")
        if per_question is None:
            st.info("`results/per_question_results.csv` not found.")
        else:
            wanted = [
                "id", "question", "is_answerable", "abstained", "correctness_verdict",
                "n_citations", "n_valid_citations", "semantic_similarity",
            ]
            show_df(per_question[[c for c in wanted if c in per_question.columns]])


# --------------------------------------------------------------------------------------
# Knowledge-base tab
# --------------------------------------------------------------------------------------
def render_kb_tab(session: dict[str, Any], info: dict | None) -> None:
    st.subheader("Knowledge base")
    stats = default_kb_stats()
    names = default_pdf_names()
    perm_chunks = sum(stats.get(n, {}).get("chunks", 0) for n in names)
    store_chunks = info["chunks_in_vector_store"] if info else perm_chunks
    uploads = list(session["uploads"].values())

    cols = st.columns(4)
    cols[0].markdown(kpi_card("Permanent PDFs", str(len(names)), "lecture notes in ChromaDB"), unsafe_allow_html=True)
    cols[1].markdown(kpi_card("Indexed chunks", str(store_chunks), "default vector store"), unsafe_allow_html=True)
    cols[2].markdown(kpi_card("Attached to this chat", str(len(uploads)), "temporary PDFs"), unsafe_allow_html=True)
    cols[3].markdown(
        kpi_card("Temporary chunks", str(sum(len(u["chunks"]) for u in uploads)), "in memory only"),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)

    st.markdown("#### 📚 Permanent lecture PDFs (ChromaDB)")
    show_df(
        pd.DataFrame(
            [
                {
                    "Document": n,
                    "Pages with text": stats.get(n, {}).get("pages", 0),
                    "Chunks": stats.get(n, {}).get("chunks", 0),
                    "Status": "Permanent · always searched (unless “Uploaded PDFs only”)",
                }
                for n in names
            ]
        )
    )

    st.markdown(f"#### 📎 Attached to this chat — “{session['title']}”")
    if not uploads:
        st.info(
            "No temporary PDFs in this chat. Attach one or more from the sidebar to ask questions about "
            "them next to the lecture notes."
        )
    else:
        show_df(
            pd.DataFrame(
                [
                    {
                        "Cited as": u["name"],
                        "Original file": u["original_name"],
                        "Pages": u["pages"],
                        "Chunks": len(u["chunks"]),
                        "Size (KB)": round(u["size"] / 1024, 1),
                    }
                    for u in uploads
                ]
            )
        )
    st.caption(
        "Uploaded PDFs belong only to this chat: they are embedded in memory, never written to ChromaDB, "
        "and a new chat starts with the default lecture notes only."
    )


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
def render_sidebar(session: dict[str, Any], system_ok: bool, info: dict | None, error: str | None) -> tuple[int, int, str]:
    session_id = session["id"]
    n_default = len(default_pdf_names())
    with st.sidebar:
        st.markdown('<div class="brand">🎓 <b>Lecture Assistant</b></div>', unsafe_allow_html=True)
        st.button("＋  New Chat", key="new_chat", on_click=cb_new_chat)

        st.markdown('<div class="side-label">Chats</div>', unsafe_allow_html=True)
        with st.container(key="chat_list"):
            ordered = sorted(st.session_state.sessions.values(), key=lambda s: s["created"], reverse=True)
            for item in ordered:
                c_title, c_del = st.columns([5, 1], gap="small")
                c_title.button(
                    f"💬 {item['title']}",
                    key=f"chat_{item['id']}",
                    type="primary" if item["id"] == session_id else "secondary",
                    on_click=cb_select,
                    args=(item["id"],),
                )
                c_del.button("🗑", key=f"del_{item['id']}", help="Delete this chat", on_click=cb_delete, args=(item["id"],))

        # ---- documents for the active chat ----
        st.markdown('<div class="side-label">Documents for this chat</div>', unsafe_allow_html=True)
        st.caption(f"📚 {n_default} lecture PDFs are always available. Files you attach here belong to this chat only.")
        for level, message in st.session_state.pop("flash", []):
            getattr(st, level if level in ("info", "success", "warning", "error") else "info")(message)
        files = st.file_uploader(
            "Attach PDF(s) to this chat",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"uploader_{session_id}_{session['uploader_nonce']}",
            help="Temporary: parsed in memory, not added to the permanent knowledge base.",
            disabled=not system_ok,
        )
        if files:
            with st.spinner("Reading and embedding PDFs…"):
                st.session_state.flash = add_uploads(session, files, get_embedder())
            session["uploader_nonce"] += 1  # fresh (empty) uploader; the files now live in the session
            st.rerun()

        for digest, upload in list(session["uploads"].items()):
            c_name, c_rm = st.columns([5, 1], gap="small")
            c_name.markdown(
                f"📎 `{upload['name']}`  \n<small>{upload['pages']} pages · {len(upload['chunks'])} chunks</small>",
                unsafe_allow_html=True,
            )
            c_rm.button(
                "✕", key=f"rm_{session_id}_{digest[:8]}", help="Remove from this chat",
                on_click=cb_remove_upload, args=(session_id, digest),
            )

        has_uploads = bool(session["uploads"])
        scope_key = f"scope_{session_id}"
        if not has_uploads:
            st.session_state[scope_key] = SCOPE_ALL
        choice = st.radio(
            "Search in",
            [SCOPE_ALL, SCOPE_UPLOADS],
            key=scope_key,
            disabled=not has_uploads,
            help="Choose whether to search the lecture notes together with your uploads, or only your uploads.",
        )
        scope = choice if has_uploads else SCOPE_ALL

        # ---- settings ----
        st.markdown('<div class="side-label">Retrieval settings</div>', unsafe_allow_html=True)
        top_k = st.slider(
            "top_k (chunks retrieved)", min_value=1, max_value=10, value=APP_DEFAULT_TOP_K, key="top_k",
            help="k=8 was selected by the tuning comparison; k=5 is the baseline.",
        )
        with st.expander("Advanced"):
            window = st.select_slider(
                "Include neighbouring chunks (±N)", options=[0, 1, 2], value=0, key="neighbor_window",
                help="Adds the chunks before/after every hit as extra context.",
            )

        # ---- status ----
        st.markdown('<div class="side-label">Status</div>', unsafe_allow_html=True)
        n_up = len(session["uploads"])
        active_docs = n_up if scope == SCOPE_UPLOADS else n_default + n_up
        lines = [
            f"🤖 Model: <code>{html.escape(GEMINI_MODEL)}</code>",
            f"📂 Active documents: <b>{active_docs}</b>"
            + (f" ({n_default} lectures + {n_up} uploaded)" if scope == SCOPE_ALL and n_up else ""),
        ]
        if info:
            lines.append(f"🧬 Embeddings: <code>{html.escape(info['embedding_model'])}</code>")
            lines.append(f"🗄️ Vector store: {info['chunks_in_vector_store']} chunks")
        lines.append(f"🔑 API key: {'✅ found' if have_api_key() else '❌ missing (.env)'}")
        st.markdown('<div class="side-card">' + "<br>".join(lines) + "</div>", unsafe_allow_html=True)
        if error:
            st.error(error)
        st.caption("Each question is answered independently; chat history is for your reference.")
    return top_k, window, scope


# --------------------------------------------------------------------------------------
# Question handling
# --------------------------------------------------------------------------------------
def handle_question(question: str, session: dict[str, Any], top_k: int, window: int, scope: str) -> None:
    first_message = not session["messages"]
    session["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving passages and generating a grounded answer…"):
                chunks = build_context(question, top_k, window, scope, session, get_embedder())
                result = answer_question(question, top_k=top_k, neighbor_window=window, chunks=chunks)
            result["scope"] = scope
            result["n_upload_docs"] = len(session["uploads"])
            render_result(result)
            session["messages"].append({"role": "assistant", "result": result})
            st.toast("✅ Answer ready — see the 💬 Chat & Q&A tab")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Something went wrong: {exc}")
            session["messages"].pop()  # drop the unanswered question
            if first_message:
                session["title"] = "New chat"


def main() -> None:
    st.set_page_config(
        page_title="AI Lecture & Document Assistant", page_icon="🎓", layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown("<style>" + CUSTOM_CSS + "</style>", unsafe_allow_html=True)
    init_state()
    session = active_session()

    info, error = None, None
    try:
        info = load_system()
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
    system_ok = info is not None

    # The chat box is created at the top level so it stays pinned to the bottom of the page.
    question = st.chat_input("Ask about the lecture notes or your attached PDFs…", disabled=not system_ok)
    pending = st.session_state.pop("pending_question", None)
    if pending:
        question = pending
    if question and not session["messages"]:
        session["title"] = make_title(question)  # auto-title from the first user message

    top_k, window, scope = render_sidebar(session, system_ok, info, error)

    tab_chat, tab_eval, tab_kb = st.tabs(["💬 Chat & Q&A", "📊 Evaluation & Benchmarks", "📄 Knowledge Base"])

    with tab_chat:
        if not system_ok:
            st.error(error or "The retrieval system could not be initialised.")
        elif not session["messages"] and not question:
            render_welcome(len(default_pdf_names()), len(session["uploads"]))
        for message in session["messages"]:
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.markdown(message["content"])
                else:
                    render_result(message["result"])
        if question and system_ok:
            handle_question(question, session, top_k, window, scope)

    with tab_eval:
        render_eval_tab()

    with tab_kb:
        render_kb_tab(session, info)


if __name__ == "__main__":
    main()
