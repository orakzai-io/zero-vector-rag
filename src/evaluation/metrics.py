"""
Evaluation metrics for retrieval and answer quality.

Retrieval metrics (computed per question, then averaged):
- Recall@3:  Did the correct chunk appear in the top 3 retrieved?
- MRR:       Reciprocal rank of the first correct chunk in top 3

Answer metrics:
- Answer accuracy: Binary (0/1) judged by GPT oss 120B (see judge.py)
- Abstention precision/recall: On out-of-scope questions, did the system refuse?

Latency metrics:
- Retrieval time (ms): median and 95th percentile
- End-to-end time to first token (ms): median and 95th percentile
- Cold start vs warm cache reported separately

Cost metrics:
- Cost per 1,000 queries (embeddings + database + LLM tokens)
- Token counts per query
- Index size / bundle size (KB)
"""


def recall_at_k(retrieved_ids: list[str], ground_truth_ids: list[str], k: int = 3) -> float:
    """1.0 if any ground truth chunk is in top-k retrieved, else 0.0"""
    top_k = retrieved_ids[:k]
    return 1.0 if any(gt in top_k for gt in ground_truth_ids) else 0.0


def mrr(retrieved_ids: list[str], ground_truth_ids: list[str]) -> float:
    """Reciprocal rank of the first relevant chunk"""
    for i, rid in enumerate(retrieved_ids):
        if rid in ground_truth_ids:
            return 1.0 / (i + 1)
    return 0.0
