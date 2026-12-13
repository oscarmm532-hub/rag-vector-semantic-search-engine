import re
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

DEFAULT_KNOWLEDGE_BASE = [
    {
        "doc_id": "DOC-01",
        "title": "Proof-of-Stake & BFT Finality Architecture",
        "category": "Distributed Systems",
        "text": (
            "Proof-of-Stake (PoS) consensus protocols achieve deterministic block finality "
            "when at least a two-thirds supermajority (66.67%) of active staked capital attests "
            "to a checkpoint. Under Byzantine Fault Tolerance (BFT) safety guarantees, the network "
            "tolerates up to one-third malicious or offline validators without chain splits. "
            "If a validator signs conflicting attestations (equivocation), protocol slashing "
            "destroys a portion of its bonded stake and ejects it from the active committee."
        ),
    },
    {
        "doc_id": "DOC-02",
        "title": "Uniswap v3 Concentrated Liquidity & Impermanent Loss",
        "category": "DeFi Quantitative",
        "text": (
            "In Automated Market Makers (AMMs), Uniswap v3 allows liquidity providers to allocate "
            "capital within custom price intervals [Pa, Pb] rather than across an infinite curve. "
            "Concentrating liquidity multiplies capital efficiency and swap fee yield while the market "
            "price remains inside the active tick range, but amplifies downward convexity risk and "
            "Impermanent Loss (divergence loss) once prices breach either boundary."
        ),
    },
    {
        "doc_id": "DOC-03",
        "title": "Limit Order Book Microstructure & Order Book Imbalance",
        "category": "Quant Finance",
        "text": (
            "Level-2 Limit Order Book (LOB) microstructure models short-term price pressure using "
            "Order Book Imbalance (OBI), defined as the normalized difference between resting bid "
            "and ask queue volumes. Volume-weighted Micro-Price adjusts the raw mid-price toward "
            "the thinner liquidity side, providing a predictive signal for next-tick price direction "
            "and execution slippage during large liquidity sweeps."
        ),
    },
    {
        "doc_id": "DOC-04",
        "title": "Smart Contract Reentrancy & Checks-Effects-Interactions",
        "category": "Web3 Security",
        "text": (
            "Reentrancy vulnerabilities (SWC-107) occur when a Solidity contract invokes an untrusted "
            "external call before updating internal state balances, enabling recursive withdrawals. "
            "Mitigation requires strict adherence to the Checks-Effects-Interactions (CEI) pattern "
            "combined with OpenZeppelin ReentrancyGuard mutex locks, while replacing tx.origin checks "
            "(SWC-115) with msg.sender role-based access control."
        ),
    },
    {
        "doc_id": "DOC-05",
        "title": "Retrieval-Augmented Generation & Hybrid Vector Search",
        "category": "AI Engineering",
        "text": (
            "Retrieval-Augmented Generation (RAG) grounds model outputs in verifiable external "
            "knowledge bases to eliminate hallucinations. Hybrid retrieval combines sparse lexical "
            "matching (TF-IDF / BM25) for exact keyword precision with dense latent semantic vectors "
            "(TruncatedSVD / neural embeddings) for conceptual recall, ranking candidate chunks via "
            "cosine similarity prior to citation-backed answer synthesis."
        ),
    },
    {
        "doc_id": "DOC-06",
        "title": "Production MLOps Drift Monitoring & Probability Calibration",
        "category": "MLOps",
        "text": (
            "Deployed machine learning models degrade under covariate shift and concept drift. "
            "Production MLOps pipelines track Population Stability Index (PSI) across input features "
            "and apply isotonic or Platt sigmoid calibration so predicted probabilities reflect true "
            "empirical event frequencies for risk-sensitive decision thresholds."
        ),
    },
]


def chunk_documents(
    documents: list[dict], chunk_words: int = 42, overlap_words: int = 12
) -> pd.DataFrame:
  """Divide documentos en fragmentos con ventana deslizante superpuesta."""
  chunks = []
  step = max(chunk_words - overlap_words, 10)

  for doc in documents:
    words = doc["text"].split()
    if len(words) <= chunk_words:
      chunks.append({
          "chunk_id": f"{doc['doc_id']}-C1",
          "doc_id": doc["doc_id"],
          "title": doc["title"],
          "category": doc["category"],
          "content": doc["text"].strip(),
      })
    else:
      idx_c = 1
      for start in range(0, len(words), step):
        segment = " ".join(words[start : start + chunk_words])
        if len(segment.split()) < 10 and idx_c > 1:
          break
        chunks.append({
            "chunk_id": f"{doc['doc_id']}-C{idx_c}",
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "category": doc["category"],
            "content": segment.strip(),
        })
        idx_c += 1

  return pd.DataFrame(chunks)


class HybridVectorRAGEngine:
  """Motor RAG híbrido (TF-IDF disperso + embeddings densos LSA/SVD) con atribución de citas."""

  def __init__(self, chunks_df: pd.DataFrame, latent_dim: int = 12):
    self.chunks_df = chunks_df.reset_index(drop=True)
    self.vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), stop_words="english", sublinear_tf=True
    )
    self.tfidf_matrix = self.vectorizer.fit_transform(self.chunks_df["content"])

    n_samples, n_features = self.tfidf_matrix.shape
    effective_dim = max(2, min(latent_dim, n_samples - 1, n_features - 1))
    self.svd = TruncatedSVD(n_components=effective_dim, random_state=42)
    raw_dense = self.svd.fit_transform(self.tfidf_matrix)
    self.dense_embeddings = normalize(raw_dense)

  def retrieve(self, query: str, top_k: int = 4, alpha_dense: float = 0.65) -> pd.DataFrame:
    """Recupera y reordena fragmentos combinando similitud semántica densa y léxica."""
    q_tfidf = self.vectorizer.transform([query])
    lexical_scores = cosine_similarity(q_tfidf, self.tfidf_matrix).ravel()

    q_dense = normalize(self.svd.transform(q_tfidf))
    dense_scores = cosine_similarity(q_dense, self.dense_embeddings).ravel()

    hybrid_scores = alpha_dense * dense_scores + (1.0 - alpha_dense) * lexical_scores

    res_df = self.chunks_df.copy()
    res_df["dense_sim"] = np.round(dense_scores, 4)
    res_df["lexical_sim"] = np.round(lexical_scores, 4)
    res_df["hybrid_score"] = np.round(hybrid_scores, 4)
    res_df = res_df.sort_values(by="hybrid_score", ascending=False).head(top_k).reset_index(drop=True)
    return res_df

  def generate_grounded_answer(self, query: str, retrieved_df: pd.DataFrame) -> dict:
    """Sintetiza una respuesta extractiva fundamentada exclusivamente en los fragmentos recuperados."""
    top_score = float(retrieved_df.loc[0, "hybrid_score"]) if len(retrieved_df) > 0 else 0.0

    if top_score < 0.14:
      return {
          "answer": (
              "Insufficient semantic grounding in the indexed knowledge base to answer this query "
              "with high confidence. Add relevant technical documentation or refine search terms."
          ),
          "confidence": top_score,
          "status": "LOW GROUNDING — ABSTAINED",
      }

    # Seleccionar oraciones más relevantes de los top-3 chunks y adjuntar citas verificables
    query_tokens = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", query.lower()))
    cited_sentences = []
    seen_texts = set()

    for _, row in retrieved_df.head(3).iterrows():
      if row["hybrid_score"] < 0.12:
        continue
      sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", row["content"]) if s.strip()]
      best_sent = sentences[0]
      best_overlap = -1
      for sent in sentences:
        sent_tokens = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", sent.lower()))
        overlap = len(query_tokens.intersection(sent_tokens))
        if overlap > best_overlap:
          best_overlap = overlap
          best_sent = sent

      if best_sent not in seen_texts:
        seen_texts.add(best_sent)
        cited_sentences.append(f"{best_sent} **[{row['chunk_id']} — {row['title']}]**")

    grounded_text = " ".join(cited_sentences)
    status = "VERIFIED GROUNDING" if top_score >= 0.32 else "MODERATE GROUNDING"

    return {
        "answer": grounded_text,
        "confidence": top_score,
        "status": status,
    }


def run_rag_pipeline(
    query: str,
    custom_title: str = "",
    custom_text: str = "",
    alpha_dense: float = 0.65,
    top_k: int = 4,
):
  """Ejecuta indexación vectorial híbrida, recuperación top-k y síntesis con citas."""
  docs = list(DEFAULT_KNOWLEDGE_BASE)
  if custom_text.strip():
    docs.append({
        "doc_id": "DOC-CUSTOM",
        "title": custom_title.strip() or "User Uploaded Technical Document",
        "category": "Custom Corpus",
        "text": custom_text.strip(),
    })

  chunks_df = chunk_documents(docs)
  engine = HybridVectorRAGEngine(chunks_df)
  retrieved_df = engine.retrieve(query=query, top_k=top_k, alpha_dense=alpha_dense)
  synthesis = engine.generate_grounded_answer(query=query, retrieved_df=retrieved_df)

  return {
      "total_docs": len(docs),
      "total_chunks": len(chunks_df),
      "embedding_dim": engine.dense_embeddings.shape[1],
      "retrieved_df": retrieved_df,
      "synthesis": synthesis,
  }
