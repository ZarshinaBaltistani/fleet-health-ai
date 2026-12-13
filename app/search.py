"""Semantic search over maintenance logs: embeddings + a vector index.

Uses a sentence-transformers model when installed (true semantic search, so
"engine running hot" finds "EGT margin trending down"). Falls back to TF-IDF
vectors so the app still works without downloading a model.
"""
import numpy as np

from .config import EMBED_MODEL


class Embedder:
    def __init__(self):
        self.kind = "tfidf"
        self._st = None
        self._tfidf = None
        try:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(EMBED_MODEL)
            self.kind = EMBED_MODEL
        except Exception:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)

    def fit(self, texts):
        if self._tfidf is not None:
            self._tfidf.fit(texts)
        return self

    def encode(self, texts) -> np.ndarray:
        if self._st is not None:
            v = self._st.encode(list(texts), normalize_embeddings=True)
            return np.asarray(v, dtype=np.float32)
        v = self._tfidf.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(norms == 0, 1, norms)


class VectorIndex:
    """In-memory cosine-similarity index. Vectors are L2-normalised, so the
    dot product is the cosine similarity. Swap for FAISS or pgvector at scale."""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.vectors = None
        self.items = []

    def build(self, items, text_key="text"):
        self.items = list(items)
        texts = [f"Engine {i['unit']}: {i[text_key]}" for i in self.items]
        self.embedder.fit(texts)
        self.vectors = self.embedder.encode(texts)
        return self

    def search(self, query: str, k: int = 5, unit=None):
        if not self.items:
            return []
        q = self.embedder.encode([query])[0]
        scores = self.vectors @ q
        order = np.argsort(-scores)
        out = []
        for i in order:
            item = self.items[i]
            if unit is not None and item["unit"] != unit:
                continue
            if scores[i] <= 0:
                break
            out.append({**item, "score": round(float(scores[i]), 3)})
            if len(out) == k:
                break
        return out
