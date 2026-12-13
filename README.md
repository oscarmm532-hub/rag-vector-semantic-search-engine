# Hybrid Vector Semantic Search & RAG Grounding Engine

An AI engineering and information retrieval platform built with **Python**, **Scikit-Learn (TF-IDF + TruncatedSVD LSA Embeddings)**, **Matplotlib**, and **Streamlit** that indexes technical documents into overlapping vector chunks, performs **hybrid dense-lexical cosine retrieval**, and synthesizes citation-backed answers with confidence abstention thresholds.

🚀 **Live Demo:** [Try the Hybrid Vector RAG Engine Here](https://oscar-rag-search.streamlit.app/)

## Hybrid Retrieval & Grounding Architecture
```mermaid
flowchart LR
    A["Technical Knowledge Base<br/>& Live User Documents"] --> B["Overlapping Chunking<br/>Sliding Window Tokenizer"]
    B --> C["Dual Vector Index<br/>Sparse TF-IDF & Dense LSA (SVD)"]
    C --> D["Hybrid Cosine Re-Ranker<br/>Weighted Dense + Lexical Score"]
    D --> E["Citation Grounding Engine<br/>Extractive Synthesis & Abstention"]
```

## Project Structure
* `src/rag_engine.py` — Splits technical documents into overlapping sliding-window chunks, constructs both sparse sublinear TF-IDF matrices and L2-normalized TruncatedSVD latent semantic embeddings, computes hybrid cosine similarity scores, and synthesizes extractive responses with verifiable chunk citations and low-confidence abstention.
* `app.py` — Interactive Streamlit RAG console supporting custom query testing, hybrid weight tuning ($\alpha$), live document injection into the vector store, and component similarity visualizations.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Hybrid Dense-Lexical Scoring:** Combines exact keyword precision (`TF-IDF`) with latent semantic recall (`TruncatedSVD`) via tunable $\alpha$-blending so domain acronyms and conceptual queries both rank accurately.
* **Hallucination Guardrail & Abstention:** Enforces a minimum semantic grounding threshold before synthesizing output, abstaining cleanly when indexed evidence is insufficient.
* **Live Corpus Indexing:** Allows real-time ingestion of custom technical documents directly from the web interface without external paid embedding APIs.

<img width="929" height="404" alt="image" src="https://github.com/user-attachments/assets/7880d462-d29d-4eb1-a304-1af54b140d1d" />
