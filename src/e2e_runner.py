"""
End-to-End RAG Answer Generation Runner (Groq Llama-3.1-8B).

Runs answer generation using the exact same LLM, prompt template, and
temperature=0 across retrieval architectures:
- System B: BM25 (Client-side, top-3 chunks)
- System A/C: Dense Vector (MiniLM, top-3 chunks)
- System D: Full-Context Baseline (all 100 chunks, no retrieval)

Features:
- Loads API keys from `.env` automatically
- Measures exact Time to First Token (TTFT), total latency, and token usage
- Incremental JSONL checkpointing (safe to interrupt and resume anytime)
- Built-in retry & backoff on rate limits (HTTP 429)

Usage:
    python3 src/e2e_runner.py --test-connection
    python3 src/e2e_runner.py --limit 10
    python3 src/e2e_runner.py --systems bm25 vector
    python3 src/e2e_runner.py
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.env_loader import load_env, chat_completion_stream, TokenRateLimiter
from src.runner import DATASETS, load_test_data, load_bm25_params
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.vector_search import VectorRetriever
from src.retrieval.full_context import build_full_context_prompt, estimate_token_count


RESULTS_DIR = BASE_DIR / "results" / "tables"
ANSWERS_JSONL = RESULTS_DIR / "e2e_answers.jsonl"


def load_completed_keys(jsonl_path: Path) -> Set[Tuple[str, str, str]]:
    """Return {(dataset, system, question_id)} already saved in checkpoint."""
    completed: Set[Tuple[str, str, str]] = set()
    if not jsonl_path.exists():
        return completed
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                completed.add((row["dataset"], row["system"], row["question_id"]))
            except json.JSONDecodeError:
                continue
    return completed


def get_generator_config() -> Tuple[str, str, str, int]:
    """Resolve generator API key, base URL, model, and TPM cap from environment."""
    api_key = (
        os.environ.get("GENERATOR_API_KEY", "").strip()
        or os.environ.get("TOKENHARBOR_API_KEY", "").strip()
        or os.environ.get("GROQ_API_KEY", "").strip()
    )
    base_url = (
        os.environ.get("GENERATOR_BASE_URL", "").strip()
        or os.environ.get("GROQ_BASE_URL", "").strip()
        or "https://tokenharbor.ai/v1"
    )
    model = os.environ.get("GENERATOR_MODEL", "deepseek-v4.1-flash:free").strip()
    tpm = int(os.environ.get("GENERATOR_TPM", "0"))
    return api_key, base_url, model, tpm


def test_connection():
    """Send one tiny test prompt to verify .env keys and model endpoints."""
    load_env()
    gen_key, gen_url, gen_model, _ = get_generator_config()

    judge_key = (
        os.environ.get("JUDGE_API_KEY", "").strip()
        or os.environ.get("GROQ_API_KEY", "").strip()
        or os.environ.get("TOKENHARBOR_API_KEY", "").strip()
    )
    judge_url = os.environ.get("JUDGE_BASE_URL", "https://api.groq.com/openai/v1").strip()
    judge_model = os.environ.get("JUDGE_MODEL", "openai/gpt-oss-120b").strip()

    print("\n--- Testing Generator Connection ---")
    print(f"Endpoint: {gen_url} | Model: {gen_model}")
    gen_res = chat_completion_stream(
        api_key=gen_key,
        base_url=gen_url,
        model=gen_model,
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        temperature=0.0,
        max_tokens=16,
    )
    print(f"Generator reply: {gen_res['text']!r} (TTFT: {gen_res['ttft_ms']} ms)")

    print("\n--- Testing Judge Connection ---")
    print(f"Endpoint: {judge_url} | Model: {judge_model}")
    judge_res = chat_completion_stream(
        api_key=judge_key,
        base_url=judge_url,
        model=judge_model,
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        temperature=0.0,
        max_tokens=16,
    )
    print(f"Judge reply: {judge_res['text']!r} (TTFT: {judge_res['ttft_ms']} ms)")
    print("\n[SUCCESS] Both Generator and Judge API connections work!")


def compute_cost_per_1k(system_name: str, avg_prompt_tok: float, avg_comp_tok: float) -> float:
    """Compute estimated USD cost per 1,000 queries from .env pricing."""
    in_cost = float(os.environ.get("GEN_INPUT_COST_PER_1M", "0.05"))
    out_cost = float(os.environ.get("GEN_OUTPUT_COST_PER_1M", "0.08"))
    embed_cost = float(os.environ.get("CLOUD_EMBED_COST_PER_1M", "0.02"))

    llm_cost_1k = ((avg_prompt_tok * in_cost) + (avg_comp_tok * out_cost)) * 1000.0 / 1_000_000.0
    if system_name == "vector" or system_name.startswith("vector_"):
        # Add query embedding cost (~20 tokens/query) for cloud vector baseline
        llm_cost_1k += (20.0 * embed_cost) * 1000.0 / 1_000_000.0
    return round(llm_cost_1k, 4)


def run_e2e(datasets: List[str], systems: List[str], limit: int, delay_sec: float, tpm_limit: Optional[int],
            embedding_model: str = "all-MiniLM-L6-v2"):
    load_env()
    api_key, base_url, model, env_tpm = get_generator_config()
    effective_tpm = env_tpm if tpm_limit is None else tpm_limit

    if not api_key:
        print("[ERROR] No generator API key found in .env (set TOKENHARBOR_API_KEY or GROQ_API_KEY).")
        sys.exit(1)

    if "full_context" in systems and 0 < effective_tpm < 25000:
        print(
            f"[WARN] Full-Context prompts are ~25K-42K tokens per query, which exceeds your {effective_tpm} TPM limit.\n"
            "       Run `--systems bm25 vector` instead, or pass `--tpm 0` if using a higher-limit model/provider."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(ANSWERS_JSONL)
    if completed:
        print(f"Resuming from checkpoint: {len(completed)} answers already recorded.")

    limiter = TokenRateLimiter(max_tokens_per_min=effective_tpm)
    vector_system = "vector" if embedding_model == "all-MiniLM-L6-v2" else f"vector_{embedding_model.replace('/', '_').replace('.', '_')}"
    vector_retriever = VectorRetriever(model_name=embedding_model) if vector_system in systems or "vector" in systems else None
    if vector_retriever is not None and "vector" in systems and embedding_model != "all-MiniLM-L6-v2":
        systems = [vector_system if s == "vector" else s for s in systems]

    for d_name in datasets:
        print(f"\n=======================================================")
        print(f"End-to-End Generation: [{d_name.upper()}]")
        print(f"=======================================================")

        chunks, test_questions = load_test_data(d_name)
        if limit > 0:
            test_questions = test_questions[:limit]

        chunk_map = {c["id"]: c for c in chunks}

        bm25 = None
        if "bm25" in systems:
            k1, b, stem = load_bm25_params(d_name)
            bm25 = BM25Retriever(k1=k1, b=b, use_stemming=stem)
            bm25.fit(chunks)

        if (vector_system in systems or "vector" in systems) and vector_retriever is not None:
            vector_retriever.fit(chunks, cache_name=f"{d_name}__{embedding_model.replace('/', '_')}")

        for sys_name in systems:
            pending_count = sum(
                1 for q in test_questions if (d_name, sys_name, q["id"]) not in completed
            )
            print(f"  System '{sys_name}': {pending_count} pending / {len(test_questions)} questions")

            for idx, q in enumerate(test_questions, start=1):
                key = (d_name, sys_name, q["id"])
                if key in completed:
                    continue

                t0 = time.perf_counter()
                if sys_name == "bm25":
                    hits = bm25.search(q["question"], top_k=3)
                    selected_chunks = [chunk_map[cid] for cid, _ in hits if cid in chunk_map]
                    retrieved_ids = [cid for cid, _ in hits]
                elif sys_name == "vector" or sys_name == vector_system:
                    hits = vector_retriever.search(q["question"], top_k=3)
                    selected_chunks = [chunk_map[cid] for cid, _ in hits if cid in chunk_map]
                    retrieved_ids = [cid for cid, _ in hits]
                elif sys_name == "full_context":
                    selected_chunks = chunks
                    retrieved_ids = [c["id"] for c in chunks]
                else:
                    raise ValueError(f"Unknown system: {sys_name}")

                retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                prompt = build_full_context_prompt(selected_chunks, q["question"])
                est_tokens = estimate_token_count(prompt) + 300
                limiter.wait_if_needed(est_tokens)

                try:
                    gen = chat_completion_stream(
                        api_key=api_key,
                        base_url=base_url,
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=1024,
                    )
                except Exception as e:
                    print(f"    [WARN] Failed on {q['id']} ({sys_name}): {e}")
                    continue

                prompt_tok = gen["prompt_tokens"] or estimate_token_count(prompt)
                comp_tok = gen["completion_tokens"] or estimate_token_count(gen["text"])
                limiter.record(prompt_tok + comp_tok)

                record = {
                    "dataset": d_name,
                    "system": sys_name,
                    "question_id": q["id"],
                    "question": q["question"],
                    "question_type": q.get("type", "unknown"),
                    "ground_truth_chunks": q.get("ground_truth_chunks", []),
                    "retrieved_ids": retrieved_ids[:3] if sys_name != "full_context" else ["ALL_100"],
                    "answer": gen["text"],
                    "retrieval_ms": retrieval_ms,
                    "llm_ttft_ms": gen["ttft_ms"],
                    "e2e_ttft_ms": round(retrieval_ms + gen["ttft_ms"], 2),
                    "total_ms": round(retrieval_ms + gen["total_ms"], 2),
                    "prompt_tokens": prompt_tok,
                    "completion_tokens": comp_tok,
                    "model": model,
                }

                with open(ANSWERS_JSONL, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                completed.add(key)

                if idx % 10 == 0 or idx == len(test_questions):
                    print(f"    [{sys_name}] {idx}/{len(test_questions)} | Last E2E TTFT: {record['e2e_ttft_ms']} ms | Prompt tokens: {prompt_tok}")

                if delay_sec > 0:
                    time.sleep(delay_sec)

    summarize_cost_latency()


def summarize_cost_latency():
    """Print and save latency & token cost table from collected answers."""
    if not ANSWERS_JSONL.exists():
        return
    rows = []
    with open(ANSWERS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return

    df = pd.DataFrame(rows)
    summary = []
    for (d_name, sys_name), grp in df.groupby(["dataset", "system"], sort=False):
        avg_in = grp["prompt_tokens"].mean()
        avg_out = grp["completion_tokens"].mean()
        summary.append({
            "Dataset": d_name.upper(),
            "System": sys_name,
            "Queries": len(grp),
            "Med Retrieval (ms)": round(grp["retrieval_ms"].median(), 2),
            "Med E2E TTFT (ms)": round(grp["e2e_ttft_ms"].median(), 2),
            "P95 E2E TTFT (ms)": round(np.percentile(grp["e2e_ttft_ms"], 95), 2),
            "Avg Prompt Tokens": int(round(avg_in)),
            "Avg Output Tokens": int(round(avg_out)),
            "Est. LLM $/1K Queries": f"${compute_cost_per_1k(sys_name, avg_in, avg_out):.4f}",
        })

    out_df = pd.DataFrame(summary)
    out_csv = RESULTS_DIR / "e2e_cost_latency.csv"
    out_df.to_csv(out_csv, index=False)
    print("\n=======================================================")
    print("END-TO-END LATENCY & TOKEN COST SUMMARY")
    print("=======================================================")
    print(out_df.to_string(index=False))
    print(f"\n[SAVED] {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-End RAG generation runner.")
    parser.add_argument("--test-connection", action="store_true", help="Test .env API keys with 1 quick prompt.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, help="Datasets to run.")
    parser.add_argument("--systems", nargs="+", default=["bm25", "vector", "full_context"], help="Systems to run.")
    parser.add_argument("--limit", type=int, default=0, help="Limit questions per dataset (0 = all 100 test Qs).")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay in seconds between API requests.")
    parser.add_argument("--tpm", type=int, default=None, help="Override GENERATOR_TPM from .env (0 = no limit).")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2",
                        help="Embedding model for Systems A/C (e.g., BAAI/bge-small-en-v1.5).")
    args = parser.parse_args()

    if args.test_connection:
        test_connection()
    else:
        run_e2e(args.datasets, args.systems, args.limit, args.delay, args.tpm,
                embedding_model=args.embedding_model)
