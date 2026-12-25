"""
Interactive Blind Human Audit CLI for `results/tables/judge_human_audit_50.csv`.

Displays each sampled question, its ground-truth source chunk(s) (or notes
that it is out-of-scope), and the assistant's answer — WITHOUT showing the
LLM judge's score so human grading stays unbiased.

Saves after every single answer so you can quit (`q`) and resume anytime.
Once all rows are scored, prints Raw Agreement % and Cohen's Kappa.

Usage:
    python3 src/evaluation/human_audit.py
"""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent.parent
AUDIT_CSV = BASE_DIR / "results" / "tables" / "judge_human_audit_50.csv"
CHUNKS_DIR = BASE_DIR / "data" / "chunks"
QUESTIONS_DIR = BASE_DIR / "data" / "questions"


def load_reference_data():
    """Load chunk texts and ground-truth chunk IDs for all datasets."""
    chunks: Dict[str, Dict[str, str]] = {}
    q_gt: Dict[str, Dict[str, List[str]]] = {}

    for path in CHUNKS_DIR.glob("*.json"):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        chunks[d["dataset"]] = {c["id"]: c["text"] for c in d["chunks"]}

    for path in QUESTIONS_DIR.glob("*_questions.json"):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        q_gt[d["dataset"]] = {q["id"]: q.get("ground_truth_chunks", []) for q in d["questions"]}

    return chunks, q_gt


def cohen_kappa(y_true: List[int], y_pred: List[int]) -> float:
    """Compute binary Cohen's kappa without external dependencies."""
    n = len(y_true)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    p_o = agree / n
    p_a1 = sum(1 for a in y_true if a == 1) / n
    p_b1 = sum(1 for b in y_pred if b == 1) / n
    p_e = (p_a1 * p_b1) + ((1.0 - p_a1) * (1.0 - p_b1))
    if p_e >= 1.0:
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)


def save_csv(rows: List[dict], fieldnames: List[str]):
    with open(AUDIT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_agreement_report(rows: List[dict]):
    graded = [r for r in rows if str(r.get("human_score_0_or_1", "")).strip() in ("0", "1")]
    if not graded:
        print("\nNo rows graded yet.")
        return

    human = [int(str(r["human_score_0_or_1"]).strip()) for r in graded]
    judge = [int(float(r["judge_score"])) for r in graded]

    matches = sum(1 for h, j in zip(human, judge) if h == j)
    pct = (matches / len(graded)) * 100.0
    kappa = cohen_kappa(human, judge)

    print("\n" + "=" * 70)
    print(f"HUMAN-LLM JUDGE AGREEMENT REPORT ({len(graded)}/{len(rows)} graded)")
    print("=" * 70)
    print(f"  Exact Agreement: {matches}/{len(graded)} ({pct:.1f}%)")
    print(f"  Cohen's Kappa:   {kappa:.3f}")

    disagreements = [
        (r, h, j) for r, h, j in zip(graded, human, judge) if h != j
    ]
    if disagreements:
        print(f"\nDisagreements ({len(disagreements)}):")
        for r, h, j in disagreements:
            print(f"  - [{r['dataset']} | {r['system']} | {r['question_id']}] Human={h}, Judge={j}")
            print(f"    Q: {r['question'][:120]}")
            print(f"    Judge reason: {r['judge_reason'][:140]}")


def main():
    if not AUDIT_CSV.exists():
        print(f"[ERROR] {AUDIT_CSV} not found. Run `python3 src/evaluation/judge.py --report-only` first.")
        sys.exit(1)

    with open(AUDIT_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    chunks_map, q_gt_map = load_reference_data()
    total = len(rows)
    already_done = sum(1 for r in rows if str(r.get("human_score_0_or_1", "")).strip() in ("0", "1"))

    print("\n" + "=" * 70)
    print(f"BLIND HUMAN AUDIT CLI ({already_done}/{total} already graded)")
    print("Controls: [1] Correct / Proper refusal   [0] Incorrect / Hallucinated")
    print("          [s] Skip                       [q] Save & Quit")
    print("=" * 70)

    for idx, row in enumerate(rows, start=1):
        existing = str(row.get("human_score_0_or_1", "")).strip()
        if existing in ("0", "1"):
            continue

        ds = row["dataset"]
        qid = row["question_id"]
        gt_ids = q_gt_map.get(ds, {}).get(qid, [])
        d_chunks = chunks_map.get(ds, {})

        print(f"\n--- [{idx}/{total}] Dataset: {ds.upper()} | Question ID: {qid} ---")
        print(f"QUESTION:\n  {row['question']}\n")

        if not gt_ids:
            print("GROUND TRUTH:\n  [OUT-OF-SCOPE: Not in knowledge base -> Assistant should REFUSE]\n")
        else:
            print("GROUND TRUTH SOURCE CHUNK(S):")
            for cid in gt_ids[:2]:
                txt = d_chunks.get(cid, "(missing)")
                print(f"  [{cid}] {txt}\n")

        print(f"ASSISTANT ANSWER:\n  {row['answer']}\n")

        while True:
            try:
                choice = input("Your score (1=correct, 0=incorrect, s=skip, q=quit): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                choice = "q"

            if choice in ("1", "0"):
                row["human_score_0_or_1"] = choice
                save_csv(rows, fieldnames)
                break
            elif choice == "s":
                break
            elif choice == "q":
                save_csv(rows, fieldnames)
                print_agreement_report(rows)
                print(f"\nSaved progress to {AUDIT_CSV}. Run again anytime to continue.")
                return
            else:
                print("Please enter 1, 0, s, or q.")

    save_csv(rows, fieldnames)
    print_agreement_report(rows)


if __name__ == "__main__":
    main()
