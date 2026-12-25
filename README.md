# When Vector Databases Are Overkill

An empirical study of zero-vector client-side retrieval for small web knowledge bases (`100` chunks across 4 domains, `400` locked test queries, `1,600` judged LLM answers, scale tests from `50` to `2,000` chunks, and live Chrome benchmarks).

## Headline Results (4-Domain Mean)

| System | Recall@3 | MRR | Answer Accuracy | Chrome Query Latency | LLM Cost / 1K Queries |
|--------|----------|-----|-----------------|----------------------|-----------------------|
| **B. Client-side BM25 (Proposed)** | `75.3%` (`91.0%` HTMX) | `0.692` | **`73.3%`** (`84.0%` HTMX) | **`0.10 ms`** (`107–171 KB`) | **`$0.0724`** (`$0` DB) |
| **A/C. Dense Vector (`all-MiniLM-L6-v2`)** | `78.2%` | `0.686` | `72.5%` | `17.1–41.1 ms` (`~23 MB` ONNX) | `$0.0712` *(+ DB hosting)* |
| **A/C. Dense Vector (`BAAI/bge-small-en-v1.5`)** | `76.8%` | `0.699` | `72.8%` | `12.1–24.7 ms` (server ONNX) | `$0.0755` *(+ DB hosting)* |
| **Ablation: Raw TF-IDF** | `62.7%` | `0.534` | — | `0.10 ms` | — |
| **D. Full Context (`100` chunks)** | `100%` *(in prompt)* | — | `78.5%` | `N/A` (`23K–35K` tok/q) | `$1.5282` (`21.1×` higher) |

> Across all four $100$-chunk domains, client-side BM25 achieves statistically indistinguishable end-to-end answer accuracy vs. both dense vector models (McNemar $p \ge 0.143$) while running `171×–411×` faster in Chrome with zero model downloads or vector DB hosting.

## Quick Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run retrieval + scale benchmarks (Table 1 & Figure 1)
python3 src/runner.py
python3 src/runner.py --scale

# 3. Run end-to-end generation + judge (Table 2, requires .env API keys)
python3 src/e2e_runner.py
python3 src/evaluation/judge.py

# 4. Run statistical tests + generate publication figures
python3 src/evaluation/stats.py

# 5. Run live Chrome browser benchmark
python3 -m http.server 8000
# Open http://localhost:8000/browser_bench/
```

## Project Structure

```
data/           → Datasets (SciFact, NFCorpus, FiQA, HTMX), 100-chunk splits, and 50–2,000 scaled sets
src/retrieval/  → Client JS/Python BM25, TF-IDF, vector search (MiniLM + BGE-small), and full-context baseline
src/evaluation/ → Recall@3/MRR metrics, GPT-OSS-120B judge, McNemar + bootstrap stats & figures
browser_bench/  → Live Chrome cold-start, warm-cache latency, payload, and heap benchmark
results/        → Saved CSV/JSONL tables and 300 DPI PNG/PDF figures
paper/          → Complete IEEEtran LaTeX source (main.tex, references.bib, figures/)
```

## Author

Shahsawar Orakzai
