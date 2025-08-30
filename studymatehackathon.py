import os
import io
import time
import json
import base64
from typing import List, Dict, Tuple

import streamlit as st
import fitz  # PyMuPDF
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer

# IBM Watson TTS
from ibm_watson import TextToSpeechV1
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator

# -------------------------
# Configuration / Constants
# -------------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5

# -------------------------
# Utilities: PDF -> text
# -------------------------
def extract_text_from_pdf(file_bytes: bytes, filename: str) -> List[Dict]:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks = []
    for page_no in range(len(doc)):
        page = doc.load_page(page_no)
        text = page.get_text("text") or ""
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        page_text = "\n".join(paragraphs)
        if not page_text:
            continue

        start = 0
        L = len(page_text)
        while start < L:
            end = min(start + CHUNK_SIZE, L)
            chunk = page_text[start:end]
            if end < L:
                last_space = chunk.rfind(" ")
                if last_space > CHUNK_SIZE // 2:
                    end = start + last_space
                    chunk = page_text[start:end]
            chunks.append({
                "text": chunk.strip(),
                "source": filename,
                "page": page_no + 1
            })
            start = end - CHUNK_OVERLAP if end < L else L
    return chunks

# -------------------------
# Embeddings + FAISS index
# -------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str = EMBED_MODEL_NAME):
    return SentenceTransformer(model_name)

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index

def embed_texts(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    embs = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    faiss.normalize_L2(embs)
    return embs

# -------------------------
# Search
# -------------------------
def search_index(index: faiss.IndexFlatIP, query_emb: np.ndarray, k: int = TOP_K) -> Tuple[np.ndarray, np.ndarray]:
    if query_emb.ndim == 1:
        query_emb = query_emb.reshape(1, -1)
    faiss.normalize_L2(query_emb)
    D, I = index.search(query_emb, k)
    return D[0], I[0]

# -------------------------
# IBM Watson TTS
# -------------------------
def setup_watson_tts(api_key: str, url: str) -> TextToSpeechV1:
    auth = IAMAuthenticator(api_key)
    tts = TextToSpeechV1(authenticator=auth)
    tts.set_service_url(url)
    return tts

def synthesize_speech(tts: TextToSpeechV1, text: str, voice: str = "en-US_AllisonV3Voice") -> bytes:
    response = tts.synthesize(text, voice=voice, accept="audio/mp3").get_result()
    return response.content

def audio_bytes_to_streamlit(audio_bytes: bytes) -> None:
    st.audio(audio_bytes, format="audio/mp3")

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="StudyMate — PDF Q&A", layout="wide")

st.title("📚 StudyMate — PDF Semantic Search")
st.markdown(
    """
Upload one or more PDFs. StudyMate will extract text, build a semantic index, and let you ask questions.  
It retrieves the most relevant passages from your documents.  
"""
)

# Sidebar: settings
with st.sidebar.expander("Settings", expanded=True):
    watson_api_key = st.text_input("IBM Watson TTS API Key", type="password")
    watson_url = st.text_input("IBM Watson TTS URL")
    top_k = st.number_input("Top K retrieved chunks", value=TOP_K, min_value=1, max_value=10, step=1)

# File uploader
uploaded_files = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)
process_btn = st.button("Process PDFs & Build Index")

# Session state
if "chunks" not in st.session_state:
    st.session_state["chunks"] = []
if "embeddings" not in st.session_state:
    st.session_state["embeddings"] = None
if "index" not in st.session_state:
    st.session_state["index"] = None
if "model" not in st.session_state:
    st.session_state["model"] = None

# Process PDFs
if process_btn:
    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
    else:
        st.info("Extracting text from PDFs...")
        all_chunks = []
        for up in uploaded_files:
            raw = up.read()
            filename = up.name
            file_chunks = extract_text_from_pdf(raw, filename)
            all_chunks.extend(file_chunks)
        st.session_state["chunks"] = all_chunks
        st.success(f"Extracted {len(all_chunks)} chunks from {len(uploaded_files)} file(s).")

        st.session_state["model"] = load_embedding_model()
        texts = [c["text"] for c in all_chunks]
        st.info("Generating embeddings...")
        embs = embed_texts(st.session_state["model"], texts)
        st.session_state["embeddings"] = embs
        st.session_state["index"] = build_faiss_index(embs)
        st.success("Index built!")

# Query UI
st.markdown("---")
st.header("Ask a question about your uploaded PDFs")
query = st.text_input("Your question:")
ask_btn = st.button("Ask")

if ask_btn:
    if not query:
        st.warning("Type a question first.")
    elif st.session_state.get("index") is None or not st.session_state.get("chunks"):
        st.warning("No index found. Upload and process PDFs first.")
    else:
        model = st.session_state["model"]
        q_emb = model.encode([query], convert_to_numpy=True)
        D, I = search_index(st.session_state["index"], q_emb, k=int(top_k))
        retrieved = []
        for idx, score in zip(I, D):
            if idx < 0 or idx >= len(st.session_state["chunks"]):
                continue
            chunk = st.session_state["chunks"][idx].copy()
            chunk["score"] = float(score)
            retrieved.append(chunk)

        st.subheader("🔎 Retrieved Passages")
        for i, r in enumerate(retrieved):
            st.markdown(f"- *[Source {i+1}]* {r['source']} — page {r['page']} (score: {r['score']:.3f})")
            st.caption(r['text'][:500].replace("\n", " ") + ("..." if len(r['text']) > 500 else ""))

        # Optional: read aloud
        if (watson_api_key or os.getenv("WATSON_APIKEY")) and (watson_url or os.getenv("WATSON_URL")):
            if st.button("🔊 Read passages aloud"):
                try:
                    tts = setup_watson_tts(watson_api_key or os.getenv("WATSON_APIKEY"),
                                           watson_url or os.getenv("WATSON_URL"))
                    joined_text = " ".join([r['text'] for r in retrieved])
                    audio_bytes = synthesize_speech(tts, joined_text[:1000])  # limit length
                    audio_bytes_to_streamlit(audio_bytes)
                except Exception as e:
                    st.error(f"Watson TTS failed: {e}")
