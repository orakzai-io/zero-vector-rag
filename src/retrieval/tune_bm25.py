"""
Hyperparameter Tuning for System B (BM25).

Grid search over:
- k1: [0.4, 0.8, 1.2, 1.6, 2.0]
- b:  [0.3, 0.5, 0.75, 0.9]
- stemming: [True, False]

IMPORTANT: Evaluates on DEV split ONLY (30 questions per dataset).
Test questions remain untouched to prevent data snooping / overfitting.
"""

import json
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.retrieval.bm25 import BM25Retriever
from src.evaluation.metrics import recall_at_k, mrr

DATASETS = ["academic", "service_faq", "business_faq", "htmx"]
K1_CANDIDATES = [0.4, 0.8, 1.2, 1.6, 2.0]
B_CANDIDATES = [0.3, 0.5, 0.75, 0.9]
STEMMING_OPTIONS = [True, False]


def load_dev_data(dataset_name: str):
    chunks_path = BASE_DIR / "data" / "chunks" / f"{dataset_name}.json"
    questions_path = BASE_DIR / "data" / "questions" / f"{dataset_name}_questions.json"

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)["chunks"]

    with open(questions_path, "r", encoding="utf-8") as f:
        all_questions = json.load(f)["questions"]

    # STRICT: Dev split only!
    dev_questions = [q for q in all_questions if q.get("split") == "dev"]
    return chunks, dev_questions


def evaluate_config(chunks, dev_questions, k1: float, b: float, use_stemming: bool):
    retriever = BM25Retriever(k1=k1, b=b, use_stemming=use_stemming)
    retriever.fit(chunks)

    recalls = []
    mrrs = []

    for q in dev_questions:
        gt = q["ground_truth_chunks"]
        if not gt:
            continue
        results = retriever.search(q["question"], top_k=3)
        retrieved_ids = [r[0] for r in results]

        recalls.append(recall_at_k(retrieved_ids, gt, k=3))
        mrrs.append(mrr(retrieved_ids, gt))

    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
    avg_mrr = sum(mrrs) / len(mrrs) if mrrs else 0.0
    return avg_recall, avg_mrr


def tune_dataset(dataset_name: str):
    print(f"\n=======================================================")
    print(f"Tuning BM25 on DEV set: {dataset_name.upper()}")
    print(f"=======================================================")
    chunks, dev_questions = load_dev_data(dataset_name)
    print(f"Total chunks: {len(chunks)} | Dev questions: {len(dev_questions)}")

    best_score = -1.0
    best_config = {}

    def_recall, def_mrr = evaluate_config(chunks, dev_questions, 1.2, 0.75, True)
    print(f"Default (k1=1.2, b=0.75, stem=True): Recall@3={def_recall:.4f}, MRR={def_mrr:.4f}")

    for stem_opt in STEMMING_OPTIONS:
        for k1 in K1_CANDIDATES:
            for b in B_CANDIDATES:
                r3, m_val = evaluate_config(chunks, dev_questions, k1, b, stem_opt)
                # Primary objective: Recall@3, tie-breaker: MRR
                composite = r3 * 1000 + m_val
                if composite > best_score:
                    best_score = composite
                    best_config = {
                        "k1": k1,
                        "b": b,
                        "use_stemming": stem_opt,
                        "dev_recall_at_3": round(r3, 4),
                        "dev_mrr": round(m_val, 4)
                    }

    print(f"Best Tuned: k1={best_config['k1']}, b={best_config['b']}, stem={best_config['use_stemming']}")
    print(f"  -> Recall@3: {best_config['dev_recall_at_3']:.4f} (delta: {best_config['dev_recall_at_3'] - def_recall:+.4f})")
    print(f"  -> MRR:      {best_config['dev_mrr']:.4f} (delta: {best_config['dev_mrr'] - def_mrr:+.4f})")

    return best_config


def main():
    results = {}
    for d in DATASETS:
        results[d] = tune_dataset(d)

    output_path = BASE_DIR / "src" / "retrieval" / "bm25_params.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[SUCCESS] Tuned hyperparameters saved to: {output_path}")


if __name__ == "__main__":
    main()
