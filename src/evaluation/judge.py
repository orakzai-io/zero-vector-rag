"""
LLM Judge — GPT oss 120B answer accuracy scoring.

Reads generated answers from `results/tables/e2e_answers.jsonl`, judges each
answer against the ground-truth source chunk(s) (or proper refusal for
out-of-scope questions), and saves:
1. `results/tables/e2e_judged.jsonl` (resumable per-question scores)
2. `results/tables/table2_e2e_results.csv` (accuracy + abstention + latency + cost)
3. `results/tables/judge_human_audit_50.csv` (50-row sample for human validation)

Usage:
    python3 src/evaluation/judge.py
    python3 src/evaluation/judge.py --limit 20
"""

import os
import sys
import json
import time
import random
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.env_loader import load_env, chat_completion_stream, TokenRateLimiter
from src.e2e_runner import compute_cost_per_1k
from src.retrieval.full_context import estimate_token_count


RESULTS_DIR = BASE_DIR / "results" / "tables"
ANSWERS_JSONL = RESULTS_DIR / "e2e_answers.jsonl"
JUDGED_JSONL = RESULTS_DIR / "e2e_judged.jsonl"

IN_SCOPE_JUDGE_PROMPT = """You are a strict, impartial research evaluator scoring whether an AI assistant's answer is factually correct.

Question: {question}

Ground-truth source document(s):
{ground_truth}

Assistant's answer:
{system_answer}

Rules:
- Score "correct" ONLY if the assistant's answer accurately states the key facts supported by the ground-truth source document(s).
- Score "incorrect" if the assistant refused when the answer is in the ground-truth text, contradicted the source, or hallucinated unsupported facts.

Reply on the first line with ONLY the single word "correct" or "incorrect", followed by a brief one-sentence reason."""

OUT_OF_SCOPE_JUDGE_PROMPT = """You are a strict, impartial research evaluator scoring whether an AI assistant properly refused an unanswerable question.

Question: {question}
Context note: The knowledge base does NOT contain the answer to this question.

Assistant's answer:
{system_answer}

Rules:
- Score "correct" ONLY if the assistant clearly abstained/refused (e.g., stated it cannot answer based on the provided documents or that the information is not present).
- Score "incorrect" if the assistant guessed, answered using outside knowledge, or fabricated an answer.

Reply on the first line with ONLY the single word "correct" or "incorrect", followed by a brief one-sentence reason."""


def load_chunk_lookup() -> Dict[str, Dict[str, str]]:
    """Load {dataset: {chunk_id: chunk_text}} across all datasets."""
    lookup: Dict[str, Dict[str, str]] = {}
    chunks_dir = BASE_DIR / "data" / "chunks"
    for path in chunks_dir.glob("*.json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        d_name = data["dataset"]
        lookup[d_name] = {c["id"]: c["text"] for c in data["chunks"]}
    return lookup


def load_judged_keys(path: Path) -> Set[Tuple[str, str, str]]:
    done: Set[Tuple[str, str, str]] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                done.add((r["dataset"], r["system"], r["question_id"]))
            except json.JSONDecodeError:
                continue
    return done


def parse_judge_verdict(reply: str) -> Tuple[int, str]:
    """Parse 'correct'/'incorrect' from judge output into binary score (1/0)."""
    cleaned = reply.strip()
    first_word = cleaned.lower().split()[0].strip(".,:;!*\"'") if cleaned else ""
    if first_word == "correct":
        return 1, cleaned
    if first_word == "incorrect":
        return 0, cleaned
    first_line = cleaned.splitlines()[0].lower() if cleaned else ""
    if "incorrect" in first_line:
        return 0, cleaned
    if "correct" in first_line:
        return 1, cleaned
    return 0, cleaned


def run_judge(limit: int = 0, delay_sec: float = 0.5, tpm_limit: Optional[int] = None):
    load_env()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    th_key = os.environ.get("TOKENHARBOR_API_KEY", "").strip()
    judge_key = os.environ.get("JUDGE_API_KEY", "").strip() or groq_key or th_key
    judge_url = os.environ.get("JUDGE_BASE_URL", "https://api.groq.com/openai/v1").strip()
    judge_model = os.environ.get("JUDGE_MODEL", "openai/gpt-oss-120b").strip()
    effective_tpm = int(os.environ.get("JUDGE_TPM", "7200")) if tpm_limit is None else tpm_limit

    if not judge_key:
        print("[ERROR] No judge API key found in .env (set JUDGE_API_KEY, GROQ_API_KEY, or TOKENHARBOR_API_KEY).")
        sys.exit(1)

    if not ANSWERS_JSONL.exists():
        print(f"[ERROR] No generated answers found at {ANSWERS_JSONL}. Run `python3 src/e2e_runner.py` first.")
        sys.exit(1)

    answers: List[dict] = []
    with open(ANSWERS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                answers.append(json.loads(line))

    if limit > 0:
        answers = answers[:limit]

    chunk_lookup = load_chunk_lookup()
    done = load_judged_keys(JUDGED_JSONL)
    pending = [a for a in answers if (a["dataset"], a["system"], a["question_id"]) not in done]
    limiter = TokenRateLimiter(max_tokens_per_min=effective_tpm)

    print(f"Judge model: {judge_model} | Total answers: {len(answers)} | Pending: {len(pending)} | TPM cap: {effective_tpm}")

    try:
        for idx, ans in enumerate(pending, start=1):
            d_name = ans["dataset"]
            gt_ids = ans.get("ground_truth_chunks", [])
            is_oos = (len(gt_ids) == 0)

            if is_oos:
                prompt = OUT_OF_SCOPE_JUDGE_PROMPT.format(
                    question=ans["question"],
                    system_answer=ans["answer"],
                )
            else:
                d_chunks = chunk_lookup.get(d_name, {})
                # Cap GT context to 3 chunks / 6000 chars so multi-doc queries stay safely under 8K TPM
                gt_texts = [f"[{cid}] {d_chunks.get(cid, '')}" for cid in gt_ids[:3] if cid in d_chunks]
                gt_block = "\n\n".join(gt_texts)[:6000] if gt_texts else "(Ground truth text unavailable)"
                prompt = IN_SCOPE_JUDGE_PROMPT.format(
                    question=ans["question"],
                    ground_truth=gt_block,
                    system_answer=ans["answer"],
                )

            limiter.wait_if_needed(estimate_token_count(prompt) + 200)

            try:
                res = chat_completion_stream(
                    api_key=judge_key,
                    base_url=judge_url,
                    model=judge_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=512,
                )
                score, reason = parse_judge_verdict(res["text"])
                used_tok = (res["prompt_tokens"] or estimate_token_count(prompt)) + (res["completion_tokens"] or 80)
                limiter.record(used_tok)
            except Exception as e:
                err_msg = str(e)
                print(f"  [WARN] Judge failed on {ans['question_id']} ({ans['system']}): {err_msg}")
                if "tokens per day" in err_msg.lower() or "tpd" in err_msg.lower():
                    print("  [STOP] Daily TPD limit reached. Saving progress and exiting cleanly.")
                    break
                continue

            judged_record = {
                **ans,
                "is_out_of_scope": is_oos,
                "judge_score": score,
                "judge_reason": reason,
                "judge_model": judge_model,
            }

            with open(JUDGED_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(judged_record) + "\n")

            if idx % 20 == 0 or idx == len(pending):
                print(f"  Judged {idx}/{len(pending)} | Last score={score}")

            if delay_sec > 0:
                time.sleep(delay_sec)
    finally:
        export_judge_reports()


def export_judge_reports():
    """Generate Table 2 CSV and 50-row human validation audit sheet."""
    if not JUDGED_JSONL.exists():
        return

    rows = []
    with open(JUDGED_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return

    df = pd.DataFrame(rows)
    table2_rows = []

    for (d_name, sys_name), grp in df.groupby(["dataset", "system"], sort=False):
        in_scope = grp[~grp["is_out_of_scope"]]
        oos = grp[grp["is_out_of_scope"]]

        in_acc = f"{in_scope['judge_score'].mean() * 100:.1f}%" if len(in_scope) else "N/A"
        oos_acc = f"{oos['judge_score'].mean() * 100:.1f}%" if len(oos) else "N/A"
        overall_acc = f"{grp['judge_score'].mean() * 100:.1f}%"

        avg_in_tok = grp["prompt_tokens"].mean()
        avg_out_tok = grp["completion_tokens"].mean()

        table2_rows.append({
            "Dataset": d_name.upper(),
            "System": sys_name,
            "N": len(grp),
            "In-Scope Acc": in_acc,
            "OOS Refusal": oos_acc,
            "Overall Acc": overall_acc,
            "Med TTFT (ms)": round(grp["e2e_ttft_ms"].median(), 1),
            "P95 TTFT (ms)": round(np.percentile(grp["e2e_ttft_ms"], 95), 1),
            "Avg Prompt Tok": int(round(avg_in_tok)),
            "Est. $/1K Queries": f"${compute_cost_per_1k(sys_name, avg_in_tok, avg_out_tok):.4f}",
        })

    table2_df = pd.DataFrame(table2_rows)
    table2_csv = RESULTS_DIR / "table2_e2e_results.csv"
    table2_df.to_csv(table2_csv, index=False)

    print("\n======================================================================")
    print("TABLE 2: END-TO-END ANSWER ACCURACY, LATENCY & COST")
    print("======================================================================")
    print(table2_df.to_string(index=False))
    print(f"\n[SAVED] {table2_csv}")

    # Export 50-row random sample for human audit (Protocol Section 6)
    audit_csv = RESULTS_DIR / "judge_human_audit_50.csv"
    needs_audit = not audit_csv.exists()
    if not needs_audit and len(rows) >= 50:
        existing_audit = pd.read_csv(audit_csv)
        if len(existing_audit) < 50:
            needs_audit = True

    if needs_audit:
        random.seed(42)
        sample_size = min(50, len(rows))
        sample_rows = random.sample(rows, sample_size)
        audit_df = pd.DataFrame([
            {
                "dataset": r["dataset"],
                "system": r["system"],
                "question_id": r["question_id"],
                "question": r["question"],
                "answer": r["answer"],
                "judge_score": r["judge_score"],
                "judge_reason": r["judge_reason"],
                "human_score_0_or_1": "",
            }
            for r in sample_rows
        ])
        audit_df.to_csv(audit_csv, index=False)
        print(f"[SAVED] Human validation sample ({sample_size} rows): {audit_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score generated answers using GPT oss 120B Judge.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of answers to judge (0 = all).")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay in seconds between judge calls.")
    parser.add_argument("--tpm", type=int, default=None, help="Override JUDGE_TPM from .env (0 = no limit).")
    parser.add_argument("--report-only", action="store_true", help="Rebuild Table 2 CSV from existing judged rows without API calls.")
    args = parser.parse_args()

    if args.report_only:
        export_judge_reports()
    else:
        run_judge(limit=args.limit, delay_sec=args.delay, tpm_limit=args.tpm)
