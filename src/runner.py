"""
Master Experiment Runner.

Executes the formal benchmark across all 4 datasets:
1. Academic (SciFact) - 100 chunks, 100 test questions
2. Service QA (NFCorpus) - 100 chunks, 100 test questions
3. Business FAQ (FiQA) - 100 chunks, 100 test questions
4. Live Site (HTMX Docs) - 100 chunks, 100 test questions

Systems evaluated:
- System B: Client-side Okapi BM25 (Tuned k1, b)
- System A/C: Dense Vector Retrieval (all-MiniLM-L6-v2, 384 dimensions)
- Ablation: Raw TF-IDF (Linear TF, no length penalty)

Usage:
    python src/runner.py                          # Run full retrieval benchmark (Table 1)
    python src/runner.py --scale                  # Run scale crossover test (50..2000 chunks)
    python src/runner.py --embedding-model BAAI/bge-small-en-v1.5
"""

import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.tfidf import TFIDFRetriever
from src.retrieval.vector_search import VectorRetriever
from src.evaluation.metrics import recall_at_k, mrr

DATASETS = ["academic", "service_faq", "business_faq", "htmx"]
SCALES = [50, 100, 250, 500, 1000, 2000]

# Human-readable vector system labels keyed by embedding model name.
VECTOR_LABELS = {
    "all-MiniLM-L6-v2": "Dense Vector (MiniLM)",
    "BAAI/bge-small-en-v1.5": "Dense Vector (BGE-small)",
}
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _vector_label(model_name: str) -> str:
    """Return the display label for a given embedding model name."""
    return VECTOR_LABELS.get(model_name, f"Dense Vector ({model_name.split('/')[-1]})")


def load_test_data(dataset_name: str):
    """Load chunks and strictly the 100 TEST questions."""
    chunks_file = BASE_DIR / "data" / "chunks" / f"{dataset_name}.json"
    questions_file = BASE_DIR / "data" / "questions" / f"{dataset_name}_questions.json"

    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)["chunks"]

    with open(questions_file, "r", encoding="utf-8") as f:
        all_q = json.load(f)["questions"]

    test_q = [q for q in all_q if q.get("split") == "test"]
    return chunks, test_q


def load_bm25_params(dataset_name: str):
    """Load tuned BM25 parameters from dev tuning."""
    params_file = BASE_DIR / "src" / "retrieval" / "bm25_params.json"
    if params_file.exists():
        with open(params_file, "r", encoding="utf-8") as f:
            all_params = json.load(f)
            if dataset_name in all_params:
                p = all_params[dataset_name]
                return p.get("k1", 1.2), p.get("b", 0.75), p.get("use_stemming", True)
    return 1.2, 0.75, True


def run_retrieval_benchmark(embedding_model: str = DEFAULT_EMBEDDING_MODEL):
    print("\n" + "=" * 70)
    print("RUNNING RETRIEVAL BENCHMARK ON 100 LOCKED TEST QUESTIONS")
    print("=" * 70)

    tables_dir = BASE_DIR / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    detailed_logs = []

    vector_retriever = None

    for d_name in DATASETS:
        print(f"\nEvaluating Domain: [{d_name.upper()}] ...")
        chunks, test_questions = load_test_data(d_name)
        k1, b, stem = load_bm25_params(d_name)

        bm25 = BM25Retriever(k1=k1, b=b, use_stemming=stem)
        bm25.fit(chunks)

        tfidf = TFIDFRetriever(use_stemming=stem)
        tfidf.fit(chunks)

        # Per-model cache key so embeddings for different models never collide
        if vector_retriever is None:
            vector_retriever = VectorRetriever(model_name=embedding_model)
        cache_name = f"{d_name}__{embedding_model.replace('/', '_')}"
        vector_retriever.fit(chunks, cache_name=cache_name)

        systems = {
            "BM25 (Client)": bm25,
            _vector_label(embedding_model): vector_retriever,
            "TF-IDF (Ablation)": tfidf,
        }

        for sys_name, retriever in systems.items():
            r1_list, r3_list, mrr_list, latencies = [], [], [], []

            for q in test_questions:
                gt = q.get("ground_truth_chunks", [])
                is_out_of_scope = (len(gt) == 0)

                t0 = time.perf_counter()
                results = retriever.search(q["question"], top_k=3)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                retrieved_ids = [r[0] for r in results]
                latencies.append(elapsed_ms)

                if not is_out_of_scope:
                    r1 = recall_at_k(retrieved_ids, gt, k=1)
                    r3 = recall_at_k(retrieved_ids, gt, k=3)
                    m_val = mrr(retrieved_ids, gt)
                    r1_list.append(r1)
                    r3_list.append(r3)
                    mrr_list.append(m_val)

                detailed_logs.append({
                    "dataset": d_name,
                    "system": sys_name,
                    "question_id": q["id"],
                    "question": q["question"],
                    "ground_truth": gt,
                    "retrieved_top3": retrieved_ids,
                    "recall_at_3": r3 if not is_out_of_scope else None,
                    "latency_ms": round(elapsed_ms, 2)
                })

            summary_rows.append({
                "Dataset": d_name.upper(),
                "System": sys_name,
                "Recall@1": f"{np.mean(r1_list)*100:.1f}%",
                "Recall@3": f"{np.mean(r3_list)*100:.1f}%",
                "MRR": f"{np.mean(mrr_list):.3f}",
                "Median Latency (ms)": f"{np.median(latencies):.2f}",
                "P95 Latency (ms)": f"{np.percentile(latencies, 95):.2f}",
            })

    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 70)
    print("TABLE 1: RETRIEVAL QUALITY & LATENCY BENCHMARK RESULTS")
    print("=" * 70)
    print(df_summary.to_string(index=False))

    # Save outputs: MERGE so multiple embedding models coexist (never overwrite).
    summary_csv = tables_dir / "table1_retrieval_benchmark.csv"
    detailed_csv = tables_dir / "raw_query_logs.csv"

    detailed_df = pd.DataFrame(detailed_logs)
    if detailed_csv.exists():
        old_logs = pd.read_csv(detailed_csv)
        detailed_df = pd.concat([old_logs, detailed_df], ignore_index=True).drop_duplicates(
            subset=["dataset", "system", "question_id"], keep="last"
        )
        print(f"[INFO] Merged retrieval logs: {len(old_logs)} existing + {len(detailed_logs)} new = {len(detailed_df)} rows.")
    detailed_df = detailed_df.sort_values(["dataset", "system", "question_id"])

    if summary_csv.exists():
        old_summary = pd.read_csv(summary_csv)
        df_summary = pd.concat([old_summary, df_summary], ignore_index=True).drop_duplicates(
            subset=["Dataset", "System"], keep="last"
        )
    df_summary = df_summary.sort_values(["Dataset", "System"])

    df_summary.to_csv(summary_csv, index=False)
    detailed_df.to_csv(detailed_csv, index=False)

    print(f"\n[SAVED] Table 1 saved to: {summary_csv}")
    print(f"[SAVED] Raw query logs saved to: {detailed_csv}")


def run_scale_crossover(embedding_model: str = DEFAULT_EMBEDDING_MODEL):
    print("\n" + "=" * 70)
    print("RUNNING SCALE CROSSOVER TEST (50, 100, 250, 500, 1000, 2000 CHUNKS)")
    print("=" * 70)

    tables_dir = BASE_DIR / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    vector_retriever = VectorRetriever(model_name=embedding_model)
    crossover_rows = []

    for d_name in DATASETS:
        _, test_questions = load_test_data(d_name)
        k1, b, stem = load_bm25_params(d_name)

        for size in SCALES:
            scaled_file = BASE_DIR / "data" / "scaled" / f"{d_name}_{size}.json"
            if not scaled_file.exists():
                continue

            with open(scaled_file, "r", encoding="utf-8") as f:
                chunks = json.load(f)["chunks"]

            chunk_id_set = {c["id"] for c in chunks}

            bm25 = BM25Retriever(k1=k1, b=b, use_stemming=stem)
            bm25.fit(chunks)

            vector_retriever.fit(chunks, cache_name=f"{d_name}_{size}__{embedding_model.replace('/', '_')}")

            bm25_recalls, vec_recalls = [], []
            bm25_lats, vec_lats = [], []

            for q in test_questions:
                gt = [c for c in q.get("ground_truth_chunks", []) if c in chunk_id_set]
                if not gt:
                    continue

                t0 = time.perf_counter()
                bm25_res = [r[0] for r in bm25.search(q["question"], top_k=3)]
                bm25_lats.append((time.perf_counter() - t0) * 1000)
                bm25_recalls.append(recall_at_k(bm25_res, gt, k=3))

                t0 = time.perf_counter()
                vec_res = [r[0] for r in vector_retriever.search(q["question"], top_k=3)]
                vec_lats.append((time.perf_counter() - t0) * 1000)
                vec_recalls.append(recall_at_k(vec_res, gt, k=3))

            if not bm25_recalls:
                continue

            bm25_r3 = np.mean(bm25_recalls) * 100
            vec_r3 = np.mean(vec_recalls) * 100

            crossover_rows.append({
                "Dataset": d_name.upper(),
                "Scale (Chunks)": size,
                "Model": embedding_model,
                "Evaluated Qs": len(bm25_recalls),
                "BM25 Recall@3": f"{bm25_r3:.1f}%",
                "Vector Recall@3": f"{vec_r3:.1f}%",
                "BM25 Med (ms)": f"{np.median(bm25_lats):.2f}",
                "Vec Med (ms)": f"{np.median(vec_lats):.2f}",
                "Winner": "BM25" if bm25_r3 >= vec_r3 else "Vector",
                "Delta (Vector - BM25)": f"{vec_r3 - bm25_r3:+.1f}%"
            })

    df_cross = pd.DataFrame(crossover_rows)
    print("\n" + "=" * 70)
    print("FIGURE 1 DATA: SCALE CROSSOVER CURVE MATRIX")
    print("=" * 70)
    print(df_cross.to_string(index=False))

    # MERGE per model so existing MiniLM scale rows are never overwritten.
    crossover_csv = tables_dir / "scale_crossover.csv"
    if crossover_csv.exists():
        old_cross = pd.read_csv(crossover_csv)
        if "Model" not in old_cross.columns:
            old_cross["Model"] = "all-MiniLM-L6-v2"
        df_cross = pd.concat([old_cross, df_cross], ignore_index=True).drop_duplicates(
            subset=["Dataset", "Scale (Chunks)", "Model"], keep="last"
        )
    df_cross.to_csv(crossover_csv, index=False)
    print(f"\n[SAVED] Scale crossover data saved to: {crossover_csv} (merged, {len(df_cross)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG vs BM25 experiments.")
    parser.add_argument("--scale", action="store_true", help="Run the scale crossover experiment.")
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"Embedding model to use for Systems A/C (default: {DEFAULT_EMBEDDING_MODEL}).",
    )
    args = parser.parse_args()

    if args.scale:
        run_scale_crossover(embedding_model=args.embedding_model)
    else:
        run_retrieval_benchmark(embedding_model=args.embedding_model)
