import os
import sys
import matplotlib.pyplot as plt
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from rag_engine import run_rag_pipeline

st.set_page_config(
    page_title="RAG Vector Semantic Search Engine", page_icon="🧠", layout="wide"
)

st.title("🧠 Hybrid Vector Semantic Search & RAG Grounding Engine")
st.markdown(
    "AI Engineering & Information Retrieval platform built with **Python**,"
    " **Scikit-Learn (TF-IDF + TruncatedSVD LSA Embeddings)**, **Matplotlib**,"
    " and **Streamlit** to perform hybrid dense-lexical semantic retrieval with"
    " verifiable citation attribution."
)

SAMPLE_QUERIES = [
    "How does Proof-of-Stake achieve BFT finality and punish validator equivocation?",
    "How do Order Book Imbalance and Micro-Price predict short-term price pressure?",
    "What mitigates smart contract reentrancy vulnerabilities in Solidity?",
    "How does concentrated liquidity in Uniswap v3 affect Impermanent Loss?",
    "How does hybrid RAG combine dense embeddings and lexical search to reduce hallucinations?",
]

with st.sidebar:
  st.header("Retrieval & Vector Index Settings")
  selected_preset = st.selectbox("Sample Technical Queries", SAMPLE_QUERIES)
  alpha_val = st.slider(
      "Hybrid Weight α (0 = Pure Lexical TF-IDF, 1 = Pure Dense SVD)",
      0.0,
      1.0,
      0.65,
      0.05,
  )
  top_k_val = st.slider("Top-K Retrieved Chunks", 2, 6, 4, 1)

  st.divider()
  st.subheader("Optional: Inject Custom Document")
  custom_doc_title = st.text_input("Document Title", placeholder="e.g., Zero-Knowledge Rollups")
  custom_doc_body = st.text_area(
      "Document Content",
      height=120,
      placeholder="Paste any technical paragraph here to index it live into the vector store...",
  )

user_query = st.text_input("Semantic Search Query", value=selected_preset)

res = run_rag_pipeline(
    query=user_query,
    custom_title=custom_doc_title,
    custom_text=custom_doc_body,
    alpha_dense=alpha_val,
    top_k=top_k_val,
)
syn = res["synthesis"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Top Hybrid Similarity", f"{syn['confidence']:.3f}")
m2.metric("Grounding Status", syn["status"].split(" — ")[0])
m3.metric("Indexed Vector Chunks", f"{res['total_chunks']} ({res['total_docs']} docs)")
m4.metric("Latent Embedding Dim", f"{res['embedding_dim']}D LSA")

st.subheader("1. Citation-Grounded RAG Response")
st.info(syn["answer"])

st.divider()

col_left, col_right = st.columns([1.25, 1])

with col_left:
  st.subheader("2. Top-K Retrieved Knowledge Chunks")
  disp_cols = ["chunk_id", "title", "category", "hybrid_score", "dense_sim", "lexical_sim", "content"]
  st.dataframe(res["retrieved_df"][disp_cols], use_container_width=True, hide_index=True)

with col_right:
  st.subheader("3. Dense vs. Lexical Similarity Breakdown")
  ret_df = res["retrieved_df"].iloc[::-1]
  fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=150)

  y_pos = range(len(ret_df))
  ax.barh(
      [y - 0.16 for y in y_pos],
      ret_df["dense_sim"],
      height=0.32,
      color="#2563eb",
      label="Dense Semantic Sim (SVD)",
  )
  ax.barh(
      [y + 0.16 for y in y_pos],
      ret_df["lexical_sim"],
      height=0.32,
      color="#10b981",
      label="Lexical Sim (TF-IDF)",
  )

  ax.set_yticks(list(y_pos))
  ax.set_yticklabels(ret_df["chunk_id"])
  ax.set_xlabel("Cosine Similarity Score")
  ax.set_title("Hybrid Retrieval Component Scores", fontsize=10.8, fontweight="bold")
  ax.set_xlim(0, 1.0)
  ax.grid(axis="x", linestyle="--", alpha=0.35)
  ax.legend(fontsize=8.3)
  plt.tight_layout()
  st.pyplot(fig)
