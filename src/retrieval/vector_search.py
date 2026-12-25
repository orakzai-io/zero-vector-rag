"""
Dense Vector Retrieval Engine (Systems A and C).

Uses the standard sentence embedding model:
    'all-MiniLM-L6-v2' (384 dimensions)

Supports:
1. sentence-transformers (PyTorch) if installed
2. fastembed (ONNX runtime) as a lightweight fallback (no PyTorch required)

Ensures exact architectural comparability:
Vector cosine similarity vs BM25 keyword matching on identical text chunks.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

EMBEDDINGS_DIR = BASE_DIR / "data" / "embeddings"


class VectorRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._backend = None
        self._model = None
        self.chunk_ids: List[str] = []
        self.chunk_embeddings: Optional[np.ndarray] = None
        self.N: int = 0

    def _init_model(self):
        """Auto-detect available backend (sentence-transformers or fastembed)."""
        if self._model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
            print(f"Loading {self.model_name} via sentence-transformers (PyTorch)...")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._backend = "sentence_transformers"
            return
        except ImportError:
            pass

        try:
            from fastembed import TextEmbedding
            print(f"Loading {self.model_name} via fastembed (ONNX)...")
            fe_name = self.model_name
            self._model = TextEmbedding(model_name=fe_name)
            self._backend = "fastembed"
            return
        except ImportError:
            pass

        raise ImportError(
            "Neither 'sentence-transformers' nor 'fastembed' is installed.\n"
            "Install one of them via:\n"
            "  pip install sentence-transformers\n"
            "or (lightweight, no PyTorch):\n"
            "  pip install fastembed"
        )

    def _encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of texts into normalized embeddings."""
        self._init_model()
        if self._backend == "sentence_transformers":
            embeddings = self._model.encode(
                texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
            )
            return np.array(embeddings, dtype=np.float32)
        elif self._backend == "fastembed":
            embeddings = list(self._model.embed(texts))
            arr = np.array(embeddings, dtype=np.float32)
            # Normalize for cosine similarity
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return arr / norms

    def fit(self, chunks: List[Dict[str, str]], cache_name: Optional[str] = None):
        """
        Embed all chunks or load precomputed embeddings from disk cache.
        chunks: [{'id': 'c1', 'text': '...'}]
        """
        self.chunk_ids = [c["id"] for c in chunks]
        self.N = len(chunks)
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

        cache_file = (EMBEDDINGS_DIR / f"{cache_name}.npy") if cache_name else None
        id_file = (EMBEDDINGS_DIR / f"{cache_name}_ids.json") if cache_name else None

        if cache_file and cache_file.exists() and id_file and id_file.exists():
            with open(id_file, "r", encoding="utf-8") as f:
                cached_ids = json.load(f)
            if cached_ids == self.chunk_ids:
                print(f"Loaded cached embeddings from: {cache_file.name}")
                self.chunk_embeddings = np.load(cache_file)
                return

        texts = [c["text"] for c in chunks]
        print(f"Computing dense embeddings for {len(texts)} chunks...")
        embeddings = self._encode(texts)
        self.chunk_embeddings = embeddings

        if cache_file and id_file:
            np.save(cache_file, embeddings)
            with open(id_file, "w", encoding="utf-8") as f:
                json.dump(self.chunk_ids, f)
            print(f"Saved embeddings cache: {cache_file.name}")

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Embed query and return top-k chunks ranked by cosine similarity.
        Returns: [(chunk_id, cosine_score), ...]
        """
        if self.chunk_embeddings is None or self.N == 0:
            return []

        query_vec = self._encode([query])[0]
        scores = np.dot(self.chunk_embeddings, query_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [(self.chunk_ids[i], float(scores[i])) for i in top_indices]


def evaluate_vector_dev(dataset_name: str):
    """Quick dev-set test for vector retrieval."""
    from src.evaluation.metrics import recall_at_k, mrr

    chunks_file = BASE_DIR / "data" / "chunks" / f"{dataset_name}.json"
    questions_file = BASE_DIR / "data" / "questions" / f"{dataset_name}_questions.json"

    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)["chunks"]

    with open(questions_file, "r", encoding="utf-8") as f:
        questions = [q for q in json.load(f)["questions"] if q.get("split") == "dev"]

    retriever = VectorRetriever()
    retriever.fit(chunks, cache_name=dataset_name)

    recalls, mrrs, latencies = [], [], []

    for q in questions:
        gt = q["ground_truth_chunks"]
        if not gt:
            continue
        t0 = time.perf_counter()
        results = retriever.search(q["question"], top_k=3)
        latencies.append((time.perf_counter() - t0) * 1000)

        retrieved_ids = [r[0] for r in results]
        recalls.append(recall_at_k(retrieved_ids, gt, k=3))
        mrrs.append(mrr(retrieved_ids, gt))

    print(f"\n=======================================================")
    print(f"[VECTOR: {dataset_name.upper()}] Dev Set Results (N={len(recalls)})")
    print(f"=======================================================")
    print(f"  Recall@3: {np.mean(recalls):.4f}")
    print(f"  MRR:      {np.mean(mrrs):.4f}")
    print(f"  Latency:  {np.median(latencies):.2f} ms (median)")


if __name__ == "__main__":
    import sys
    dataset = sys.argv[1] if len(sys.argv) > 1 else "business_faq"
    evaluate_vector_dev(dataset)
