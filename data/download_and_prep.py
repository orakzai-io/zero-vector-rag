"""
Download and prepare standard, peer-reviewed benchmark datasets (BEIR)
subsampled to the small-knowledge-base regime (50 - 500 chunks).

Datasets used:
1. SciFact (Academic / Scientific factual retrieval)
2. NFCorpus (Medical / Service technical QA)
3. FiQA (Business / Financial FAQ and QA)

Uses Hugging Face Hub (Cloudflare global CDN) for fast, reliable downloading
without university server timeouts.

Requirements:
    pip install datasets
"""

import os
import sys
import json
import random
from pathlib import Path

# Fixed seed for 100% reproducibility
random.seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_DIR = DATA_DIR / "chunks"
QUESTIONS_DIR = DATA_DIR / "questions"
SCALED_DIR = DATA_DIR / "scaled"

DATASET_CONFIGS = {
    "academic": {
        "hf_name": "BeIR/scifact",
        "hf_qrels": "BeIR/scifact-qrels",
        "title": "Academic (SciFact)",
        "target_chunks": 100,
        "dev_questions": 30,
        "test_questions": 100,
    },
    "service_faq": {
        "hf_name": "BeIR/nfcorpus",
        "hf_qrels": "BeIR/nfcorpus-qrels",
        "title": "Service QA (NFCorpus)",
        "target_chunks": 100,
        "dev_questions": 30,
        "test_questions": 100,
    },
    "business_faq": {
        "hf_name": "BeIR/fiqa",
        "hf_qrels": "BeIR/fiqa-qrels",
        "title": "Business FAQ (FiQA)",
        "target_chunks": 100,
        "dev_questions": 30,
        "test_questions": 100,
    }
}


def load_from_huggingface(hf_name: str, hf_qrels: str):
    """Load BEIR corpus, queries, and qrels using Hugging Face datasets."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("\n[ERROR] The 'datasets' library is required to download from Hugging Face CDN.")
        print("Please run:  pip install datasets\n")
        sys.exit(1)

    print(f"Loading '{hf_name}' from Hugging Face CDN...")
    corpus_ds = load_dataset(hf_name, "corpus")
    queries_ds = load_dataset(hf_name, "queries")
    qrels_ds = load_dataset(hf_qrels)

    corpus = {}
    for row in corpus_ds["corpus"]:
        cid = str(row["_id"])
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        corpus[cid] = f"{title}\n{text}".strip()

    queries = {}
    for row in queries_ds["queries"]:
        qid = str(row["_id"])
        queries[qid] = row["text"].strip()

    qrels = {}
    split_name = "test" if "test" in qrels_ds else ("dev" if "dev" in qrels_ds else list(qrels_ds.keys())[0])
    for row in qrels_ds[split_name]:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        score = float(row["score"])
        if score > 0:
            if qid not in qrels:
                qrels[qid] = []
            qrels[qid].append(cid)

    return corpus, queries, qrels


def process_dataset(domain_key: str, config: dict):
    print(f"\n{'='*55}")
    print(f"Processing: {config['title']}")
    print(f"{'='*55}")

    corpus, queries, qrels = load_from_huggingface(config["hf_name"], config["hf_qrels"])
    print(f"Loaded {len(corpus):,} docs and {len(queries):,} total queries.")

    total_target_questions = config["dev_questions"] + config["test_questions"]  # 30 + 100 = 130

    # Build a strictly controlled knowledge base of EXACTLY target_chunks (100 chunks)
    target_k = config["target_chunks"]

    # Filter to queries with valid positive ground-truth docs in the corpus
    valid_qids = [qid for qid, cids in qrels.items() if qid in queries and any(c in corpus for c in cids)]
    random.shuffle(valid_qids)

    # Select queries and ensure their primary ground-truth chunks fit in the 100-chunk budget
    # We allocate ~75-85 chunks to ground truth and the rest to realistic distractors
    gt_budget = int(target_k * 0.80)  # ~80 chunks for answers
    
    final_chunk_ids = []
    selected_in_scope_qids = []

    for qid in valid_qids:
        cids = [c for c in qrels[qid] if c in corpus]
        if not cids:
            continue
        primary_cid = cids[0]
        if primary_cid in final_chunk_ids:
            # Chunk already in KB, can reuse
            selected_in_scope_qids.append(qid)
        elif len(final_chunk_ids) < gt_budget:
            final_chunk_ids.append(primary_cid)
            selected_in_scope_qids.append(qid)

        if len(selected_in_scope_qids) >= int(total_target_questions * 0.85):
            break

    # Out-of-scope queries (15% of queries whose answers are deliberately not in the KB)
    remaining_qids = [q for q in valid_qids if q not in selected_in_scope_qids]
    target_out_of_scope = total_target_questions - len(selected_in_scope_qids)
    selected_out_of_scope_qids = remaining_qids[:target_out_of_scope]

    selected_qids = selected_in_scope_qids + selected_out_of_scope_qids
    random.shuffle(selected_qids)

    # Fill remaining slots up to target_chunks (exactly 100) with realistic distractor chunks
    all_corpus_ids = list(corpus.keys())
    random.shuffle(all_corpus_ids)
    for cid in all_corpus_ids:
        if len(final_chunk_ids) >= target_k:
            break
        if cid not in final_chunk_ids:
            final_chunk_ids.append(cid)

    random.shuffle(final_chunk_ids)
    chunk_id_set = set(final_chunk_ids)

    dev_qids = selected_qids[: config["dev_questions"]]
    test_qids = selected_qids[config["dev_questions"] :]

    print(f"Controlled Knowledge Base: EXACTLY {len(final_chunk_ids)} chunks.")
    print(f"Selected {len(selected_qids)} queries: {len(dev_qids)} Dev | {len(test_qids)} Test")

    chunks_data = [{"id": cid, "text": corpus[cid]} for cid in final_chunk_ids]
    chunk_id_set = set(final_chunk_ids)

    questions_data = []
    for qid in dev_qids:
        questions_data.append({
            "id": f"q_{qid}",
            "question": queries[qid],
            "ground_truth_chunks": [c for c in qrels[qid] if c in chunk_id_set],
            "split": "dev"
        })

    for qid in test_qids:
        questions_data.append({
            "id": f"q_{qid}",
            "question": queries[qid],
            "ground_truth_chunks": [c for c in qrels[qid] if c in chunk_id_set],
            "split": "test"
        })

    chunks_file = CHUNKS_DIR / f"{domain_key}.json"
    questions_file = QUESTIONS_DIR / f"{domain_key}_questions.json"

    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump({"dataset": domain_key, "total_chunks": len(chunks_data), "chunks": chunks_data}, f, indent=2)

    with open(questions_file, "w", encoding="utf-8") as f:
        json.dump({"dataset": domain_key, "total_questions": len(questions_data), "questions": questions_data}, f, indent=2)

    print(f"Saved: {chunks_file.name}")
    print(f"Saved: {questions_file.name}")

    create_scaled_corpora(domain_key, corpus, chunk_id_set)


def create_scaled_corpora(domain_key, corpus, base_chunk_ids):
    """Build scale-test corpora for RQ3 across all domains: 50, 100, 250, 500, 1000, 2000 chunks."""
    print(f"\n--- Generating Scale Test Corpora for {domain_key.upper()} (50, 100, 250, 500, 1000, 2000 chunks) ---")
    scales = [50, 100, 250, 500, 1000, 2000]
    all_corpus_ids = list(corpus.keys())
    random.shuffle(all_corpus_ids)

    base_list = list(base_chunk_ids)

    for size in scales:
        if len(corpus) < size:
            print(f"Skipping size {size} for {domain_key} (corpus only has {len(corpus)} docs)")
            continue
        selected_chunks = base_list[:min(len(base_list), size)]
        seen = set(selected_chunks)
        for cid in all_corpus_ids:
            if len(selected_chunks) >= size:
                break
            if cid not in seen:
                selected_chunks.append(cid)
                seen.add(cid)

        scaled_file = SCALED_DIR / f"{domain_key}_{size}.json"
        chunks_data = [{"id": cid, "text": corpus[cid]} for cid in selected_chunks]
        with open(scaled_file, "w", encoding="utf-8") as f:
            json.dump({"dataset": domain_key, "size": size, "chunks": chunks_data}, f, indent=2)
        print(f"Generated {scaled_file.name} ({len(chunks_data)} chunks)")


def main():
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    QUESTIONS_DIR.mkdir(parents=True, exist_ok=True)
    SCALED_DIR.mkdir(parents=True, exist_ok=True)

    for domain_key, config in DATASET_CONFIGS.items():
        process_dataset(domain_key, config)

    print("\n" + "="*55)
    print("[SUCCESS] All 3 benchmark datasets and scales prepared!")
    print("  - Academic:    data/chunks/academic.json & questions")
    print("  - Service QA:  data/chunks/service_faq.json & questions")
    print("  - Business QA: data/chunks/business_faq.json & questions")
    print("  - Scale sets:  data/scaled/academic_[50,100,250,500].json")
    print("="*55)


if __name__ == "__main__":
    main()
