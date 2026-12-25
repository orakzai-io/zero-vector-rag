"""
Ablation System: Raw TF-IDF Retrieval.

Unlike BM25, standard TF-IDF has:
1. Linear term frequency (no saturation parameter k1)
2. No document length normalization (no parameter b)

Used as an ablation baseline to demonstrate the empirical benefits of BM25.
"""

import math
from typing import List, Dict, Tuple
from src.retrieval.bm25 import tokenize


class TFIDFRetriever:
    def __init__(self, use_stemming: bool = True):
        self.use_stemming = use_stemming
        self.chunk_ids: List[str] = []
        self.term_freqs: List[Dict[str, int]] = []
        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.N: int = 0

    def fit(self, chunks: List[Dict[str, str]]):
        self.chunk_ids = []
        self.term_freqs = []
        self.doc_freqs = {}
        self.N = len(chunks)

        for chunk in chunks:
            self.chunk_ids.append(chunk["id"])
            tokens = tokenize(chunk["text"], use_stemming=self.use_stemming)
            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.term_freqs.append(tf)

            for t in tf.keys():
                self.doc_freqs[t] = self.doc_freqs.get(t, 0) + 1

        self.idf = {}
        for term, df in self.doc_freqs.items():
            self.idf[term] = math.log((self.N / (df + 1.0)) + 1.0)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        query_tokens = tokenize(query, use_stemming=self.use_stemming)
        scores = [0.0] * self.N

        for token in query_tokens:
            if token not in self.idf:
                continue
            idf_val = self.idf[token]

            for i in range(self.N):
                tf = self.term_freqs[i].get(token, 0)
                if tf > 0:
                    # Raw TF * IDF (no saturation, no length penalty)
                    scores[i] += tf * idf_val

        ranked = [(self.chunk_ids[i], scores[i]) for i in range(self.N)]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
