"""
Statistical Analysis & Publication Figure Generator.

Implements all paired statistical tests and plots required by the protocol:
1. McNemar's test (exact binomial when discordant pairs < 25, chi-squared otherwise)
2. Paired bootstrap 95% confidence intervals (2,000 resamples)
3. HTMX question-type breakdown (exact vs paraphrase vs multi-chunk)
4. Retrieval-to-Answer correlation (does Recall@3 predict judge accuracy?)
5. Publication-ready figures (300 DPI PNG + vector PDF) in `results/figures/`

Usage:
    python3 src/evaluation/stats.py
"""

import ast
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent
TABLES_DIR = BASE_DIR / "results" / "tables"
FIGURES_DIR = BASE_DIR / "results" / "figures"
QUESTIONS_DIR = BASE_DIR / "data" / "questions"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SYSTEM_COLORS = {
    "BM25 (Client)": "#1f77b4",
    "Dense Vector (MiniLM)": "#d62728",
    "Dense Vector (BGE-small)": "#ff7f0e",
    "TF-IDF (Ablation)": "#7f7f7f",
    "bm25": "#1f77b4",
    "vector": "#d62728",
    "vector_BAAI_bge-small-en-v1_5": "#ff7f0e",
    "full_context": "#2ca02c",
}

_COLOR_FALLBACK = "#9467bd"


def system_color(name: str) -> str:
    """Return a stable color for a system name, with a fallback for new models."""
    return SYSTEM_COLORS.get(name, _COLOR_FALLBACK)


# Display labels for vector system keys written to e2e_judged.jsonl.
# Keys are slugged in e2e_runner.run_e2e; labels must match runner.VECTOR_LABELS
# so the e2e merge against raw_query_logs.csv ("Dense Vector (MiniLM)", ...) works.
VECTOR_KEY_LABELS = {
    "vector": "Dense Vector (MiniLM)",
    "vector_BAAI_bge-small-en-v1_5": "Dense Vector (BGE-small)",
}


def vector_key_label(key: str) -> str:
    """Return the display label for a vector system key, with a readable fallback."""
    if key in VECTOR_KEY_LABELS:
        return VECTOR_KEY_LABELS[key]
    suffix = key.split("_", 1)[1].replace("_", " ") if "_" in key else key
    return f"Dense Vector ({suffix})"


# Display labels for embedding model names (used by scale_crossover.csv "Model" column).
# Must match runner.VECTOR_LABELS so figures and logs use the same names.
EMBEDDING_MODEL_LABELS = {
    "all-MiniLM-L6-v2": "Dense Vector (MiniLM)",
    "BAAI/bge-small-en-v1.5": "Dense Vector (BGE-small)",
}


def embedding_model_label(model_name: str) -> str:
    """Return the display label for an embedding model name, with a readable fallback."""
    return EMBEDDING_MODEL_LABELS.get(model_name, f"Dense Vector ({model_name.split('/')[-1]})")


def mcnemar_test(system_a_correct: List[bool], system_b_correct: List[bool]) -> Tuple[float, float, int, int]:
    """
    Paired McNemar's test comparing binary outcomes (A vs B).
    Uses exact binomial test when discordant pairs (n10 + n01) < 25,
    and continuity-corrected chi-squared otherwise.
    Returns: (statistic, p_value, n10_a_only, n01_b_only)
    """
    if len(system_a_correct) != len(system_b_correct):
        raise ValueError("Paired lists must have equal length.")

    n10 = sum(1 for a, b in zip(system_a_correct, system_b_correct) if a and not b)
    n01 = sum(1 for a, b in zip(system_a_correct, system_b_correct) if (not a) and b)
    n_disc = n10 + n01

    if n_disc == 0:
        return 0.0, 1.0, n10, n01

    if n_disc < 25:
        res = binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided")
        return float(min(n10, n01)), float(res.pvalue), n10, n01

    stat = ((abs(n10 - n01) - 1.0) ** 2) / n_disc
    p_val = float(chi2.sf(stat, df=1))
    return float(stat), p_val, n10, n01


def paired_bootstrap_ci(
    scores_a: List[float],
    scores_b: List[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Bootstrap 95% confidence interval for the paired mean difference (A - B).
    Returns: (mean_diff, ci_low, ci_high)
    """
    arr_a = np.asarray(scores_a, dtype=float)
    arr_b = np.asarray(scores_b, dtype=float)
    diffs = arr_a - arr_b
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)

    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return float(diffs.mean()), low, high


def bootstrap_mean_ci(scores: List[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float, float]:
    """Bootstrap CI for a single system's mean score."""
    arr = np.asarray(scores, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def run_retrieval_stats(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute paired McNemar & bootstrap CIs on Recall@3 across all datasets."""
    in_scope = raw_df[raw_df["recall_at_3"].notna()].copy()
    rows = []

    for d_name, d_grp in in_scope.groupby("dataset", sort=False):
        piv = d_grp.pivot(index="question_id", columns="system", values="recall_at_3").dropna()
        bm25_scores = piv["BM25 (Client)"].tolist()

        vector_cols = [c for c in piv.columns if str(c).startswith("Dense Vector")]
        baselines = vector_cols + ["TF-IDF (Ablation)"]
        for baseline in baselines:
            if baseline not in piv.columns:
                continue
            base_scores = piv[baseline].tolist()
            diff, ci_lo, ci_hi = paired_bootstrap_ci(bm25_scores, base_scores)
            _, p_val, n10, n01 = mcnemar_test(
                [x >= 1.0 for x in bm25_scores],
                [x >= 1.0 for x in base_scores],
            )
            rows.append({
                "Dataset": d_name.upper(),
                "Comparison": f"BM25 vs {baseline}",
                "N": len(piv),
                "BM25 R@3": f"{np.mean(bm25_scores)*100:.1f}%",
                "Baseline R@3": f"{np.mean(base_scores)*100:.1f}%",
                "Diff (pp)": f"{diff*100:+.1f}",
                "95% Bootstrap CI (pp)": f"[{ci_lo*100:+.1f}, {ci_hi*100:+.1f}]",
                "Wins (BM25/Base)": f"{n10}/{n01}",
                "McNemar p": f"{p_val:.4f}",
                "Sig (p<0.05)": "Yes" if p_val < 0.05 else "No",
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLES_DIR / "stats_retrieval_paired.csv", index=False)
    print("\n" + "=" * 78)
    print("PAIRED RETRIEVAL SIGNIFICANCE (RECALL@3: McNemar's Test & 95% Bootstrap CI)")
    print("=" * 78)
    print(out_df.to_string(index=False))
    return out_df


def run_htmx_type_breakdown(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Break down HTMX Recall@3 by exact, paraphrase, and multi_chunk types (RQ4)."""
    htmx_q_path = QUESTIONS_DIR / "htmx_questions.json"
    if not htmx_q_path.exists():
        return pd.DataFrame()

    with open(htmx_q_path, "r", encoding="utf-8") as f:
        q_types = {q["id"]: q.get("type", "unknown") for q in json.load(f)["questions"]}

    htmx_logs = raw_df[(raw_df["dataset"] == "htmx") & (raw_df["recall_at_3"].notna())].copy()
    htmx_logs["q_type"] = htmx_logs["question_id"].map(q_types)

    rows = []
    for q_type in ["exact", "paraphrase", "multi_chunk"]:
        sub = htmx_logs[htmx_logs["q_type"] == q_type]
        if sub.empty:
            continue
        vec_cols = [c for c in sub["system"].unique() if str(c).startswith("Dense Vector")]
        for sys_name in ["BM25 (Client)"] + sorted(vec_cols) + ["TF-IDF (Ablation)"]:
            s_sub = sub[sub["system"] == sys_name]
            if s_sub.empty:
                continue
            rows.append({
                "Question Type": q_type,
                "System": sys_name,
                "N": len(s_sub),
                "Recall@3 (%)": round(s_sub["recall_at_3"].mean() * 100, 1),
                "Med Latency (ms)": round(s_sub["latency_ms"].median(), 2),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLES_DIR / "stats_htmx_breakdown.csv", index=False)
    print("\n" + "=" * 78)
    print("HTMX QUESTION-TYPE BREAKDOWN (RQ4: Exact vs Paraphrase vs Multi-Chunk)")
    print("=" * 78)
    print(out_df.to_string(index=False))
    return out_df


def run_e2e_stats(raw_df: pd.DataFrame):
    """Analyze paired E2E judge accuracy and Recall@3 -> Answer Accuracy correlation."""
    judged_path = TABLES_DIR / "e2e_judged.jsonl"
    if not judged_path.exists():
        return

    records = []
    with open(judged_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        return

    jdf = pd.DataFrame(records)
    rows = []

    for d_name, d_grp in jdf.groupby("dataset", sort=False):
        piv = d_grp.pivot(index="question_id", columns="system", values="judge_score").dropna()
        if len(piv) < 10 or "bm25" not in piv.columns:
            continue
        bm25_scores = piv["bm25"].tolist()

        vector_keys = [c for c in piv.columns if c == "vector" or str(c).startswith("vector_")]
        for other in vector_keys + ["full_context"]:
            if other not in piv.columns:
                continue
            other_scores = piv[other].tolist()
            diff, ci_lo, ci_hi = paired_bootstrap_ci(bm25_scores, other_scores)
            _, p_val, n10, n01 = mcnemar_test(
                [x == 1 for x in bm25_scores],
                [x == 1 for x in other_scores],
            )
            rows.append({
                "Dataset": d_name.upper(),
                "Comparison": f"bm25 vs {other}",
                "Paired N": len(piv),
                "BM25 Acc": f"{np.mean(bm25_scores)*100:.1f}%",
                "Other Acc": f"{np.mean(other_scores)*100:.1f}%",
                "Diff (pp)": f"{diff*100:+.1f}",
                "95% CI (pp)": f"[{ci_lo*100:+.1f}, {ci_hi*100:+.1f}]",
                "Wins (BM25/Other)": f"{n10}/{n01}",
                "McNemar p": f"{p_val:.4f}",
            })

    if rows:
        out_df = pd.DataFrame(rows)
        out_df.to_csv(TABLES_DIR / "stats_e2e_paired.csv", index=False)
        print("\n" + "=" * 78)
        print("PAIRED END-TO-END ANSWER ACCURACY STATS (Judge Scores)")
        print("=" * 78)
        print(out_df.to_string(index=False))

    # Protocol Experiment #6: Does Recall@3 predict answer accuracy?
    # Map e2e system keys (e2e_judged.jsonl) to the display labels in raw_query_logs.csv.
    sys_map = {"bm25": "BM25 (Client)"}
    for v_key in [c for c in jdf["system"].unique() if c == "vector" or str(c).startswith("vector_")]:
        sys_map[v_key] = vector_key_label(v_key)
    j_rag = jdf[jdf["system"].isin(sys_map.keys()) & (~jdf["is_out_of_scope"])].copy()
    j_rag["ret_system"] = j_rag["system"].map(sys_map)

    merged = j_rag.merge(
        raw_df[["dataset", "system", "question_id", "recall_at_3"]],
        left_on=["dataset", "ret_system", "question_id"],
        right_on=["dataset", "system", "question_id"],
        how="inner",
    ).dropna(subset=["recall_at_3", "judge_score"])

    if len(merged) >= 10:
        r_val, p_val = pearsonr(merged["recall_at_3"], merged["judge_score"])
        acc_hit = merged[merged["recall_at_3"] == 1.0]["judge_score"].mean() * 100
        acc_miss = merged[merged["recall_at_3"] == 0.0]["judge_score"].mean() * 100
        print("\n" + "=" * 78)
        print(f"RETRIEVAL -> ANSWER CORRELATION (N={len(merged)} in-scope RAG pairs)")
        print("=" * 78)
        print(f"  Pearson r = {r_val:.3f} (p = {p_val:.4e})")
        print(f"  Answer accuracy when Recall@3 = 1: {acc_hit:.1f}%")
        print(f"  Answer accuracy when Recall@3 = 0: {acc_miss:.1f}%")


def save_figure(fig, stem: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED FIGURE] {png_path.name} & {pdf_path.name}")


def plot_scale_crossover():
    """Figure 1: Recall@3 vs Corpus Size (50 -> 2000 chunks), per embedding model."""
    scale_csv = TABLES_DIR / "scale_crossover.csv"
    if not scale_csv.exists():
        return
    df = pd.read_csv(scale_csv)
    if "Model" not in df.columns:
        df["Model"] = "all-MiniLM-L6-v2"
    df["BM25_R3"] = df["BM25 Recall@3"].str.rstrip("%").astype(float)
    df["Vec_R3"] = df["Vector Recall@3"].str.rstrip("%").astype(float)

    datasets = ["ACADEMIC", "SERVICE_FAQ", "BUSINESS_FAQ", "HTMX"]
    present = [d for d in datasets if d in df["Dataset"].unique()]

    fig, axes = plt.subplots(1, len(present), figsize=(3.8 * len(present), 3.6), sharey=True)
    if len(present) == 1:
        axes = [axes]

    models = list(df["Model"].unique())
    for ax, d_name in zip(axes, present):
        sub = df[df["Dataset"] == d_name]
        scales = sorted(sub["Scale (Chunks)"].unique())
        x_pos = np.arange(len(scales))

        # BM25 is identical across embedding models; draw a single line.
        bm25_line = (
            sub.drop_duplicates(subset=["Scale (Chunks)"])
            .set_index("Scale (Chunks)")["BM25_R3"]
            .reindex(scales)
        )
        ax.plot(x_pos, bm25_line.values, marker="o", linewidth=2,
                color=system_color("BM25 (Client)"), label="BM25 (Client)")

        for model in models:
            m_line = sub[sub["Model"] == model].set_index("Scale (Chunks)")["Vec_R3"].reindex(scales)
            if m_line.notna().sum() == 0:
                continue
            m_label = embedding_model_label(model)
            ax.plot(x_pos, m_line.values, marker="s", linewidth=2, linestyle="--",
                    color=system_color(m_label), label=m_label)

        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(s) for s in scales], rotation=30)
        ax.set_title(d_name.replace("_", " "))
        ax.set_xlabel("Corpus Size (Chunks)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Recall@3 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(handles), 3),
               frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save_figure(fig, "fig1_scale_crossover")


def plot_retrieval_and_latency(raw_df: pd.DataFrame):
    """Figure 2: Recall@3 with 95% CIs + Median Retrieval Latency across all 4 datasets."""
    in_scope = raw_df[raw_df["recall_at_3"].notna()]
    datasets = ["academic", "service_faq", "business_faq", "htmx"]
    systems = ["BM25 (Client)"] + sorted(
        [c for c in in_scope["system"].unique() if str(c).startswith("Dense Vector")]
    ) + ["TF-IDF (Ablation)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    x = np.arange(len(datasets))
    n_sys = len(systems)
    width = min(0.25, 0.78 / max(n_sys, 1))

    for idx, sys_name in enumerate(systems):
        means, err_lo, err_hi, med_lats = [], [], [], []
        for d in datasets:
            sub = in_scope[(in_scope["dataset"] == d) & (in_scope["system"] == sys_name)]
            m, lo, hi = bootstrap_mean_ci(sub["recall_at_3"].tolist())
            means.append(m * 100)
            err_lo.append((m - lo) * 100)
            err_hi.append((hi - m) * 100)
            all_sub = raw_df[(raw_df["dataset"] == d) & (raw_df["system"] == sys_name)]
            med_lats.append(all_sub["latency_ms"].median())

        offset = (idx - (n_sys - 1) / 2.0) * width
        ax1.bar(
            x + offset, means, width,
            yerr=[err_lo, err_hi], capsize=3,
            color=system_color(sys_name), label=sys_name, alpha=0.9,
        )
        ax2.bar(
            x + offset, med_lats, width,
            color=system_color(sys_name), label=sys_name, alpha=0.9,
        )

    labels = [d.upper().replace("_", " ") for d in datasets]
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Recall@3 (%) ± 95% CI")
    ax1.set_title("Retrieval Accuracy (100-Chunk Sites)")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_yscale("log")
    ax2.set_ylabel("Median Search Latency (ms, log scale)")
    ax2.set_title("Per-Query Retrieval Latency")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=min(n_sys, 4), frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save_figure(fig, "fig2_retrieval_and_latency")


def plot_htmx_breakdown(htmx_df: pd.DataFrame):
    """Figure 3: HTMX question-type breakdown (Exact vs Paraphrase vs Multi-Chunk)."""
    if htmx_df.empty:
        return
    q_types = ["exact", "paraphrase", "multi_chunk"]
    systems = ["BM25 (Client)"] + sorted(
        [c for c in htmx_df["System"].unique() if str(c).startswith("Dense Vector")]
    ) + ["TF-IDF (Ablation)"]

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    x = np.arange(len(q_types))
    n_sys = len(systems)
    width = min(0.25, 0.78 / max(n_sys, 1))

    for idx, sys_name in enumerate(systems):
        vals = []
        for qt in q_types:
            row = htmx_df[(htmx_df["Question Type"] == qt) & (htmx_df["System"] == sys_name)]
            vals.append(float(row["Recall@3 (%)"].iloc[0]) if not row.empty else 0.0)
        offset = (idx - (n_sys - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, color=system_color(sys_name), label=sys_name, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(["Exact Syntax", "Paraphrase / Concept", "Multi-Chunk"])
    ax.set_ylabel("Recall@3 (%)")
    ax.set_ylim(0, 114)
    ax.set_title("HTMX Retrieval by Query Type (RQ4)", pad=26)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="upper center", ncol=min(n_sys, 4), bbox_to_anchor=(0.5, 1.09), fontsize=8)
    fig.tight_layout()
    save_figure(fig, "fig3_htmx_query_types")


def plot_cost_vs_accuracy():
    """Figure 4: Clean 2-panel comparison of LLM Cost ($/1K) vs Judged Accuracy."""
    judged_path = TABLES_DIR / "e2e_judged.jsonl"
    cost_csv = TABLES_DIR / "e2e_cost_latency.csv"
    if not judged_path.exists() or not cost_csv.exists():
        return

    records = [json.loads(line) for line in open(judged_path, "r", encoding="utf-8") if line.strip()]
    if not records:
        return
    jdf = pd.DataFrame(records)
    cdf = pd.read_csv(cost_csv)

    datasets = ["HTMX", "ACADEMIC", "SERVICE_FAQ", "BUSINESS_FAQ"]
    sys_keys = [k for k in jdf["system"].unique() if k == "bm25" or k == "vector" or str(k).startswith("vector_") or k == "full_context"]
    vector_keys = [k for k in sys_keys if k == "vector" or str(k).startswith("vector_")]
    systems = [("bm25", "BM25 (Client)")] + [(k, vector_key_label(k)) for k in vector_keys] + [("full_context", "Full Context")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    x = np.arange(len(datasets))
    n_sys = len(systems)
    width = min(0.25, 0.78 / max(n_sys, 1))

    for idx, (sys_key, sys_label) in enumerate(systems):
        accs, costs = [], []
        for d in datasets:
            sub = jdf[(jdf["dataset"] == d.lower()) & (jdf["system"] == sys_key)]
            c_row = cdf[(cdf["Dataset"] == d) & (cdf["System"] == sys_key)]
            accs.append(sub["judge_score"].mean() * 100.0 if not sub.empty else 0.0)
            costs.append(float(str(c_row["Est. LLM $/1K Queries"].iloc[0]).lstrip("$")) if not c_row.empty else 0.0)

        offset = (idx - (n_sys - 1) / 2.0) * width
        b1 = ax1.bar(x + offset, accs, width, color=system_color(sys_key), label=sys_label, alpha=0.9)
        b2 = ax2.bar(x + offset, costs, width, color=system_color(sys_key), label=sys_label, alpha=0.9)
        for bar in b1:
            h = bar.get_height()
            ax1.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5)
        for bar in b2:
            h = bar.get_height()
            # Keep compact cost labels non-overlapping on low RAG bars
            label_txt = f"${h:.2f}" if h >= 0.5 else f".{int(round(h * 100)):02d}"
            ax2.annotate(label_txt, xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5)

    labels = [d.replace("_", " ") for d in datasets]
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Overall Answer Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("End-to-End Answer Accuracy (GPT-OSS-120B Judge)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Estimated LLM Cost ($ per 1K Queries)")
    ax2.set_ylim(0, 2.15)
    ax2.set_title("Token Cost per 1,000 Queries (~21x Lower with RAG)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=min(n_sys, 4), frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save_figure(fig, "fig4_cost_vs_accuracy")


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_csv = TABLES_DIR / "raw_query_logs.csv"
    if not raw_csv.exists():
        print(f"[ERROR] {raw_csv} not found. Run `python3 src/runner.py` first.")
        sys.exit(1)

    raw_df = pd.read_csv(raw_csv)
    run_retrieval_stats(raw_df)
    htmx_df = run_htmx_type_breakdown(raw_df)
    run_e2e_stats(raw_df)

    print("\n--- Generating Publication Figures ---")
    plot_scale_crossover()
    plot_retrieval_and_latency(raw_df)
    plot_htmx_breakdown(htmx_df)
    plot_cost_vs_accuracy()
    print("\n[SUCCESS] Statistical analysis and figures complete!")


if __name__ == "__main__":
    main()
