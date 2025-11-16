# app.py
import os
import uuid
import time
import base64
from pathlib import Path

import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

# ---------------- App config ----------------
st.set_page_config(page_title="Campus Helpdesk Bot (Offline)", page_icon="🎓", layout="wide")
st.title("🎓 Campus Helpdesk Bot")
st.caption("No APIs, no cost — local embeddings + vector search for FAQ answers.")

# ---------- Settings ----------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PERSIST_DIR = ".chroma"
COLLECTION_NAME = "campus_faq"
SAMPLE_CSV = "faq.csv"
ACCENT = "#1e90ff"

# ---------- CSS: tighten spacing and dark theme (brace-escaped) ----------
def apply_dark_css(accent_hex=ACCENT, background_path: str = "static/background.jpg"):
    img_b64 = ""
    if os.path.exists(background_path):
        with open(background_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

    css = """
    <style>
    /* reduce top/between-element spacing so caption sits close to info row */
    .block-container {{
        padding-top: 8px !important;
        padding-bottom: 16px !important;
    }}
    .stCaption {{
        margin-top: -6px;
        margin-bottom: 6px;
        color: #cfe3ff !important;
    }}
    /* background */
    .stApp {{
        background-color: #07101a;
        background-image: {bg};
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        min-height: 100vh;
        color: #eaf2ff;
    }}
    .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;
        z-index: 0;
        background: linear-gradient(180deg, rgba(4,6,12,0.65), rgba(6,10,20,0.82));
        backdrop-filter: blur(4px);
    }}
    .block-container, .appview-container, .main {{
        position: relative;
        z-index: 1;
    }}
    header[data-testid="stHeader"] {{
        background: transparent;
        padding-top: 4px;
        padding-bottom: 4px;
    }}

    /* info-row and cards */
    .info-row {{
        display:flex;
        gap:18px;
        margin:6px 0 12px 0;
        align-items:stretch;
    }}
    .info-card {{
        flex:1;
        background: rgba(10,14,20,0.55);
        padding:14px;
        border-radius:10px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.55);
    }}
    .info-title {{
        font-size:13px;
        color:#bcdcff;
        margin-bottom:6px;
        font-weight:700;
    }}
    .info-body {{
        color:#e6f1ff;
        font-size:16px;
        font-weight:600;
    }}

    /* suggestion chips */
    .chip {{
        display:inline-block;
        margin:6px 6px 6px 0;
        padding:10px 14px;
        border-radius:999px;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.03);
        color: #eaf2ff;
        cursor: pointer;
        box-shadow: 0 6px 18px rgba(0,0,0,0.45);
    }}
    .chip:hover {{ transform: translateY(-3px); transition: all .12s ease-in-out; }}

    /* chat/message styling */
    .stChatMessage, .stMarkdown, .stExpander, .stText, .stButton > button {{
        background: rgba(18,22,28,0.66) !important;
        color: #eaf2ff !important;
        border-radius: 12px !important;
        padding: 10px !important;
        box-shadow: 0 6px 18px rgba(0,0,0,0.45) !important;
        backdrop-filter: blur(4px) !important;
    }}
    textarea[placeholder] {{
        background: rgba(255,255,255,0.02) !important;
        color: #eaf2ff !important;
        border-radius: 10px !important;
        padding: 12px !important;
    }}
    .stButton>button, .stSlider>div input[type="range"] {{
        background-color: {accent} !important;
        border-color: {accent} !important;
    }}
    .stCaption, .stText {{
        color: #cfe3ff !important;
    }}

    @media (max-width:900px) {{
        .info-row {{ flex-direction:column; gap:12px; }}
    }}
    </style>
    """.format(bg=(f'url("data:image/png;base64,{img_b64}")' if img_b64 else "none"), accent=accent_hex)

    st.markdown(css, unsafe_allow_html=True)

apply_dark_css()

# ---------------- Load embedder once ----------------
if "embedder" not in st.session_state:
    st.session_state.embedder = SentenceTransformer(EMBED_MODEL)

# ---------------- Chroma client ----------------
client = chromadb.PersistentClient(path=PERSIST_DIR)
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
try:
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
except Exception:
    collection = client.create_collection(name=COLLECTION_NAME, embedding_function=ef)

# ---------------- Helpers ----------------
def clear_collection(col):
    try:
        ids = col.get()["ids"]
        if ids:
            col.delete(ids=ids)
    except Exception:
        pass

def index_df(col, df: pd.DataFrame):
    required = {"question", "answer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    docs, metas, ids = [], [], []
    for _, row in df.iterrows():
        q = str(row.get("question", "")).strip()
        a = str(row.get("answer", "")).strip()
        if not q or not a:
            continue
        cat = str(row.get("category", "")).strip()
        src = str(row.get("source", "")).strip()
        docs.append(f"Q: {q}\nA: {a}")
        metas.append({"question": q, "answer": a, "category": cat, "source": src})
        ids.append(str(uuid.uuid4()))
    if not docs:
        raise ValueError("No valid rows to index.")
    col.add(documents=docs, metadatas=metas, ids=ids)

def retrieve(query: str, top_k: int):
    try:
        if collection.count() == 0:
            return None
    except Exception:
        return None
    res = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return res

def index_csv_file(path: str):
    df = pd.read_csv(path)
    clear_collection(collection)
    index_df(collection, df)
    st.session_state["last_indexed_file"] = str(path)
    st.session_state["last_indexed_time"] = time.time()
    try:
        st.session_state["indexed_count"] = int(collection.count())
    except Exception:
        st.session_state["indexed_count"] = 0

# initialize session lists for history and sources_list
if "history" not in st.session_state:
    st.session_state["history"] = []
if "sources_list" not in st.session_state:
    st.session_state["sources_list"] = []

# ---------------- Quick suggestion chips ----------------
SUGGESTIONS = [
    "When are admissions office hours?",
    "How do I get my conduct certificate?",
    "Where can I submit clearance forms?",
    "How to replace lost ID card?",
    "What are library timings?"
]

# ---------------- Sidebar (collapsed advanced settings) ----------------
try:
    indexed = st.session_state.get("indexed_count", int(collection.count()))
except Exception:
    indexed = 0
st.sidebar.markdown("### Data status")
st.sidebar.write(f"Indexed items: **{indexed}**")
if "last_indexed_file" in st.session_state:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.session_state["last_indexed_time"]))
    st.sidebar.caption(f"Last indexed: {st.session_state['last_indexed_file']} at {ts}")
else:
    st.sidebar.caption("Auto-index uses faq.csv on first run (if .chroma is empty).")

with st.sidebar.expander("Dataset & advanced settings (expand to change CSV / rebuild)", expanded=False):
    uploaded = st.file_uploader("Upload FAQ CSV", type=["csv"], help="Must contain 'question' and 'answer' columns")
    use_sample = st.checkbox("Load sample data (from repo)", value=True)
    k = st.slider("Top-K results", min_value=1, max_value=5, value=st.session_state.get("k", 3))
    threshold = st.slider("Confidence threshold (0–1)", 0.0, 1.0, st.session_state.get("threshold", 0.30), 0.05,
                         help="If similarity score is below this, the bot will say it couldn't find an exact match.")
    if st.button("(Re)build index"):
        try:
            if uploaded is not None:
                tmp = "tmp_uploaded_faq.csv"
                with open(tmp, "wb") as f:
                    f.write(uploaded.getbuffer())
                index_csv_file(tmp)
                os.remove(tmp)
                st.success(f"Indexed {collection.count()} items from uploaded CSV.")
            elif use_sample and os.path.exists(SAMPLE_CSV):
                index_csv_file(SAMPLE_CSV)
                st.success(f"Indexed {collection.count()} items from sample CSV.")
            else:
                st.warning("No CSV provided. Upload a file or enable sample data.")
        except Exception as e:
            st.error(f"Indexing failed: {e}")

    if st.button("Reset to default FAQs"):
        try:
            clear_collection(collection)
            if os.path.exists(SAMPLE_CSV):
                index_csv_file(SAMPLE_CSV)
                st.success("Reset: indexed default sample FAQs.")
            else:
                st.warning("Default sample not found.")
        except Exception as e:
            st.error(f"Reset failed: {e}")

st.session_state["k"] = k
st.session_state["threshold"] = threshold

# ---------------- Auto-index sample if collection empty ----------------
try:
    col_count = collection.count()
except Exception:
    col_count = 0

if col_count == 0 and os.path.exists(SAMPLE_CSV):
    try:
        with st.spinner("Auto-indexing default FAQs so the bot is ready..."):
            index_csv_file(SAMPLE_CSV)
            st.sidebar.success(f"Auto-indexed sample ({collection.count()} items).")
    except Exception as e:
        st.sidebar.error(f"Auto-index failed: {e}")

# ---------------- Main UI: info-row (kept) ----------------
info_quick = f"""
<div class="info-card">
  <div class="info-title">Quick tips</div>
  <div class="info-body">Ask clear, specific questions</div>
  <div style="margin-top:8px;color:#bcdcff;font-size:13px;">Use suggested questions to start quickly</div>
</div>
"""
info_how = f"""
<div class="info-card">
  <div class="info-title">How it works</div>
  <div class="info-body">Embeddings → Vector search</div>
  <div style="margin-top:8px;color:#bcdcff;font-size:13px;">We convert questions to vectors and match the closest FAQ entries.</div>
</div>
"""
info_update = f"""
<div class="info-card">
  <div class="info-title">Want to update FAQs?</div>
  <div class="info-body">Open dataset</div>
  <div style="margin-top:8px;color:#bcdcff;font-size:13px;">Sidebar → Dataset & advanced settings</div>
</div>
"""
st.markdown(f'<div class="info-row">{info_quick}{info_how}{info_update}</div>', unsafe_allow_html=True)

st.markdown("#### Need quick help? Try one of the suggested questions:")

cols = st.columns([1, 1, 1, 1, 1])
for i, sug in enumerate(SUGGESTIONS):
    key_name = f"suggest_{i}"
    if cols[i % len(cols)].button(sug, key=key_name):
        res = retrieve(sug, st.session_state.get("k", 3))
        hist = st.session_state.get("history", [])
        sources = st.session_state.get("sources_list", [])
        hist.append(("user", sug))
        sources.append(None)
        if res is None or not res.get("metadatas"):
            reply = "No FAQs indexed yet. Open 'Dataset & advanced settings' in the sidebar to upload a CSV and click (Re)build index."
            hist.append(("assistant", reply))
            sources.append(None)
        else:
            metadatas = res["metadatas"][0]
            distances = res.get("distances", [[1.0] * len(metadatas)])[0]
            sims = [1.0 / (1.0 + d) for d in distances]
            packed = list(zip(metadatas, sims))
            best_meta, best_sim = packed[0]
            if best_sim >= st.session_state.get("threshold", 0.30):
                reply = best_meta.get("answer", "I found a relevant entry.")
            else:
                reply = ("I couldn't find an exact answer in the FAQs. See the closest matches in the sources panel. Try rephrasing or add this to the CSV.")
            source_items = []
            for m, sim in packed:
                si = {
                    "question": m.get("question", ""),
                    "answer": m.get("answer", ""),
                    "category": m.get("category", ""),
                    "source": m.get("source", ""),
                    "similarity": sim,
                }
                source_items.append(si)
            hist.append(("assistant", reply))
            sources.append(source_items)
        st.session_state["history"] = hist
        st.session_state["sources_list"] = sources

# Render chat history with sources expander
for idx, (role, content) in enumerate(st.session_state["history"]):
    with st.chat_message(role):
        st.markdown(content)
    if role == "assistant":
        srcs = st.session_state.get("sources_list", [None] * len(st.session_state["history"]))
        if idx < len(srcs) and srcs[idx]:
            with st.expander("Show sources"):
                for i, s in enumerate(srcs[idx], start=1):
                    q = s.get("question", "")
                    a = s.get("answer", "")
                    cat = s.get("category", "")
                    src = s.get("source", "")
                    sim = s.get("similarity", 0.0)
                    st.markdown(f"**[{i}]** **Q:** {q}\n\n**A:** {a}")
                    if cat or src:
                        st.caption(f"{cat} • {src} • similarity≈{sim:.2f}")

# SINGLE chat input with unique key
prompt = st.chat_input("Ask a campus question… e.g., 'When are admissions office hours?' ", key="main_chat_input")

def handle_user_prompt(text: str):
    hist = st.session_state.get("history", [])
    sources = st.session_state.get("sources_list", [])
    hist.append(("user", text))
    sources.append(None)

    res = retrieve(text, st.session_state.get("k", 3))
    if res is None or not res.get("metadatas"):
        reply = "No FAQs indexed yet. Open 'Dataset & advanced settings' in the sidebar to upload a CSV and click (Re)build index."
        hist.append(("assistant", reply))
        sources.append(None)
        st.session_state["history"] = hist
        st.session_state["sources_list"] = sources
        return

    metadatas = res["metadatas"][0]
    distances = res.get("distances", [[1.0] * len(metadatas)])[0]
    sims = [1.0 / (1.0 + d) for d in distances]
    packed = list(zip(metadatas, sims))
    best_meta, best_sim = packed[0]
    if best_sim >= st.session_state.get("threshold", 0.30):
        reply = best_meta.get("answer", "I found a relevant entry.")
    else:
        reply = ("I couldn't find an exact answer in the FAQs. See the closest matches in the sources panel. Try rephrasing or add this to the CSV.")
    source_items = []
    for m, sim in packed:
        si = {
            "question": m.get("question", ""),
            "answer": m.get("answer", ""),
            "category": m.get("category", ""),
            "source": m.get("source", ""),
            "similarity": sim,
        }
        source_items.append(si)
    hist.append(("assistant", reply))
    sources.append(source_items)
    st.session_state["history"] = hist
    st.session_state["sources_list"] = sources
    try:
        st.session_state["indexed_count"] = int(collection.count())
    except Exception:
        st.session_state["indexed_count"] = 0

if prompt:
    handle_user_prompt(prompt)
