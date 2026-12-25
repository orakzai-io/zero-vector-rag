"""
Okapi BM25 Retrieval Engine with Porter Stemming and Stopword Removal.

Pure Python implementation: zero external dependencies required.
Can run standalone or as part of the benchmark suite.
"""

import math
import re
from typing import List, Dict, Tuple, Optional

# Standard IR 128 English Stopwords
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's",
    "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on",
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some",
    "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we",
    "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with",
    "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your",
    "yours", "yourself", "yourselves"
}


class SimplePorterStemmer:
    """Lightweight rule-based suffix stemmer (Step 1-2 Porter approximation)."""
    @staticmethod
    def stem(word: str) -> str:
        if len(word) <= 3:
            return word
        if word.endswith("sses"):
            word = word[:-2]
        elif word.endswith("ies"):
            word = word[:-2]
        elif word.endswith("ss"):
            pass
        elif word.endswith("s"):
            word = word[:-1]

        if word.endswith("eed"):
            if len(word) > 4:
                word = word[:-1]
        elif word.endswith("ed") and len(word) > 4:
            word = word[:-2]
        elif word.endswith("ing") and len(word) > 5:
            word = word[:-3]

        if word.endswith("tional"):
            word = word[:-4] + "e"
        elif word.endswith("enci"):
            word = word[:-1] + "e"
        elif word.endswith("izer"):
            word = word[:-1]
        elif word.endswith("ation"):
            word = word[:-3] + "e"
        elif word.endswith("al") and len(word) > 4:
            word = word[:-2]
        elif word.endswith("able") and len(word) > 6:
            word = word[:-4]

        return word


def tokenize(text: str, use_stemming: bool = True, remove_stopwords: bool = True) -> List[str]:
    """Tokenize, lowercase, strip punctuation, remove stopwords, and apply stemming."""
    tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    result = []
    for token in tokens:
        if remove_stopwords and token in STOPWORDS:
            continue
        if use_stemming:
            token = SimplePorterStemmer.stem(token)
        result.append(token)
    return result


class BM25Retriever:
    """
    Okapi BM25 scoring model.

    Formula:
        score(D, Q) = sum_{q in Q} IDF(q) * (f(q, D) * (k1 + 1)) / (f(q, D) + k1 * (1 - b + b * (|D| / avgdl)))
    """
    def __init__(self, k1: float = 1.2, b: float = 0.75, use_stemming: bool = True):
        self.k1 = k1
        self.b = b
        self.use_stemming = use_stemming

        self.chunk_ids: List[str] = []
        self.doc_lengths: List[int] = []
        self.avgdl: float = 0.0
        self.doc_freqs: Dict[str, int] = {}
        self.term_freqs: List[Dict[str, int]] = []
        self.idf: Dict[str, float] = {}
        self.N: int = 0

    def fit(self, chunks: List[Dict[str, str]]):
        """Index a list of chunks: [{'id': 'c1', 'text': '...'}]"""
        self.chunk_ids = []
        self.doc_lengths = []
        self.term_freqs = []
        self.doc_freqs = {}
        self.N = len(chunks)

        total_length = 0
        for chunk in chunks:
            self.chunk_ids.append(chunk["id"])
            tokens = tokenize(chunk["text"], use_stemming=self.use_stemming)
            length = len(tokens)
            self.doc_lengths.append(length)
            total_length += length

            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.term_freqs.append(tf)

            for t in tf.keys():
                self.doc_freqs[t] = self.doc_freqs.get(t, 0) + 1

        self.avgdl = (total_length / self.N) if self.N > 0 else 0.0

        self.idf = {}
        for term, df in self.doc_freqs.items():
            self.idf[term] = math.log(((self.N - df + 0.5) / (df + 0.5)) + 1.0)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Return top_k ranked (chunk_id, score) pairs."""
        query_tokens = tokenize(query, use_stemming=self.use_stemming)
        scores = [0.0] * self.N

        for token in query_tokens:
            if token not in self.idf:
                continue
            idf_val = self.idf[token]

            for i in range(self.N):
                tf = self.term_freqs[i].get(token, 0)
                if tf == 0:
                    continue
                doc_len = self.doc_lengths[i]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
                scores[i] += idf_val * (numerator / denominator)

        ranked = [(self.chunk_ids[i], scores[i]) for i in range(self.N)]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
