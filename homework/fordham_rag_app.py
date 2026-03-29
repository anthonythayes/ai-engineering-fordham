"""
Streamlit app for Fordham University RAG .

Run from repo root: streamlit run homework/fordham_rag_app.py
"""

from __future__ import annotations

from pathlib import Path

import litellm
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# --- Match homework-5.ipynb (retrieval + generation cells) ---
EMBEDDING_MODEL = "text-embedding-3-small"
TOP_K = 5
GENERATION_MODEL = "openai/gpt-5-mini"
GEN_MAX_TOKENS = 1024
GEN_TEMPERATURE = 1.0

SYSTEM_PROMPT = """You are a helpful assistant for Fordham University. Answer using ONLY the provided context passages about Fordham.
If the context does not contain enough information to answer, say so clearly and do not invent facts.
Keep answers concise and accurate. You may mention which source (URL) supports key claims when helpful."""


def _embeddings_dir() -> Path:
    return Path(__file__).resolve().parent / "embeddings"


@st.cache_resource
def load_embeddings_and_chunks() -> tuple[np.ndarray, pd.DataFrame]:
    """Load pre-computed embeddings and chunk metadata; align row counts."""
    embeddings_path = _embeddings_dir() / "chunk_embeddings.npy"
    chunks_path = _embeddings_dir() / "chunks_metadata.parquet"
    if not embeddings_path.is_file():
        raise FileNotFoundError(f"Missing embeddings file: {embeddings_path}")
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Missing chunk metadata: {chunks_path}")

    embeddings = np.load(embeddings_path)
    saved_chunks_df = pd.read_parquet(chunks_path, engine="pyarrow")

    n_emb, n_meta = len(embeddings), len(saved_chunks_df)
    if n_emb == n_meta:
        chunks_df = saved_chunks_df
    elif n_emb < n_meta:
        chunks_df = saved_chunks_df.iloc[:n_emb].copy()
    else:
        raise ValueError(
            f"More embeddings ({n_emb}) than chunk rows ({n_meta}). "
            "Regenerate chunks_metadata.parquet or remove stale chunk_embeddings.npy."
        )
    return embeddings, chunks_df


def retrieve_chunks(
    question: str,
    embeddings: np.ndarray,
    chunks_df: pd.DataFrame,
    top_k: int = 5,
    model: str = EMBEDDING_MODEL,
) -> pd.DataFrame:
    """Retrieve the most relevant chunks using semantic search."""
    response = litellm.embedding(model=model, input=[question])
    query_embedding = np.array(response.data[0]["embedding"])

    query_norm = query_embedding / np.linalg.norm(query_embedding)
    doc_norms = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarities = doc_norms @ query_norm

    top_k_indices = np.argsort(-similarities)[:top_k]
    results = chunks_df.iloc[top_k_indices].copy()
    results["similarity_score"] = similarities[top_k_indices]
    results["rank"] = range(1, top_k + 1)

    return results[
        ["rank", "similarity_score", "page_name", "url", "text", "chunk_id"]
    ]


def format_context(retrieved: pd.DataFrame) -> str:
    """Turn retrieved chunk rows into a single context string for the prompt."""
    parts = []
    for i, (_, row) in enumerate(retrieved.iterrows(), start=1):
        parts.append(
            f"[Passage {i} | {row['page_name']}]\n"
            f"URL: {row['url']}\n{row['text']}\n"
        )
    return "\n---\n".join(parts)


def generate_answer(
    question: str,
    retrieved: pd.DataFrame,
    model: str = GENERATION_MODEL,
    max_tokens: int = GEN_MAX_TOKENS,
    temperature: float = GEN_TEMPERATURE,
) -> str:
    """Call the LLM with system + user messages; context comes from retrieved chunks."""
    context = format_context(retrieved)
    user_content = (
        f"Context from Fordham website excerpts:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer based on the context above."
    )
    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    msg = response.choices[0].message.content
    return (msg or "").strip()


def main() -> None:
    st.set_page_config(
        page_title="Fordham RAG",
        page_icon="🎓",
        layout="centered",
    )
    st.title("Fordham University Q&A")
    st.caption(
        "Ask a question about Fordham. Answers use retrieved website excerpts and an LLM."
    )

    try:
        embeddings, chunks_df = load_embeddings_and_chunks()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except ValueError as e:
        st.error(str(e))
        st.stop()

    with st.form("question_form", clear_on_submit=False):
        question = st.text_area(
            "Your question",
            placeholder="e.g. How do I apply for financial aid?",
            height=100,
        )
        submitted = st.form_submit_button("Ask")

    if not submitted:
        return
    q = (question or "").strip()
    if not q:
        st.warning("Please enter a question.")
        return

    with st.spinner("Retrieving context and generating an answer…"):
        retrieved = retrieve_chunks(q, embeddings, chunks_df, top_k=TOP_K)
        answer = generate_answer(q, retrieved)

    st.subheader("Answer")
    st.markdown(answer)

    st.subheader("Sources")
    for _, row in retrieved.iterrows():
        with st.expander(
            f"#{int(row['rank'])} — {row['page_name']} "
            f"(score {float(row['similarity_score']):.4f})"
        ):
            st.markdown(f"**URL:** [{row['url']}]({row['url']})")
            preview = row["text"] if len(str(row["text"])) <= 800 else str(row["text"])[:800] + "…"
            st.text(preview)


if __name__ == "__main__":
    main()
