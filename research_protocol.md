When Vector Databases Are Overkill: An Empirical Study of Zero-Vector Client-Side Retrieval for Small Web Knowledge Bases

Research protocol and working plan · Author: Shahsawar Orakzai · Status: frozen before experiments begin (any later change is logged as a deviation)

1. Goal

Test whether small public websites (under about 100 pages) need a vector database and embeddings, or whether a simple in-browser keyword search (BM25) is good enough. The paper asks when and by how much, not whether vectors are "bad".

Type: quantitative, comparative, benchmark study. No users or surveys. Only code and numbers.

2. Research questions
RQ1 (accuracy): On small knowledge bases, how close does client-side BM25 get to vector retrieval in Recall@3 and answer accuracy?
RQ2 (cost and latency): How much latency and cost is saved by skipping embeddings and a vector database, measured end to end?
RQ3 (crossover): At what knowledge base size, and for which query types, do vectors start to win?
RQ4 (weakness): How much worse is BM25 on paraphrased and synonym-heavy questions?
3. Hypotheses (defined before running anything)
H1: On knowledge bases under 150 chunks, BM25 Recall@3 is within 5 percentage points of vector retrieval. "Within" means the 95% confidence interval of the paired difference lies above -5 points.
H2: Median retrieval latency of client-side BM25 is at least 3x lower than cloud vector retrieval. Also report end-to-end time to first token, where the gap will be smaller.
H3: Vector retrieval overtakes BM25 on exact-match questions only beyond about 500 chunks, but wins on paraphrase questions at every size.

If any hypothesis fails, report it as a finding. A negative result is still a paper.

4. Systems under test

All systems use the same LLM, same prompt, same temperature (0), same top-k. Only retrieval changes.

System	Retrieval	Where it runs
A. Cloud vector RAG	Embedding model + Supabase pgvector, top-3	Server
B. Client-side BM25 (proposed)	BM25 on a static JSON file, with stemming and stopwords, top-3	Browser
C. Client-side vector RAG	Same embedding model as A, run in the browser (Transformers.js), cosine similarity, top-3	Browser
D. Full-context baseline	Entire knowledge base in the prompt, no retrieval	None
E. Hybrid (optional)	BM25 + dense scores combined	Browser or server

Rules:

A and C must use the same embedding model so the comparison measures architecture, not model choice.
Tune BM25 (k1, b, tokenization, stemming) on a dev split, never on the test questions. A naive BM25 is a weak baseline for your own method.
LLM: DeepSeek v4.1 Flash (`deepseek-v4.1-flash:free` via TokenHarbor) for generation. Judge LLM: GPT oss 120B (`openai/gpt-oss-120b`) for answer accuracy evaluation (different model family avoids self-preference bias).
5. Datasets

To eliminate author/query-formulation bias and ensure full third-party reproducibility, we evaluate on established, peer-reviewed human query benchmarks (BEIR) subsampled to the small-knowledge-base regime (50–500 chunks).

Dataset	Source (BEIR Benchmark)	Domain	Chunks	Dev Qs	Test Qs
D1 Academic	SciFact	Scientific factual retrieval & QA	~100	30	100
D2 Service QA	NFCorpus	Medical & service technical QA	~100	30	100
D3 Business FAQ	FiQA	Financial & business customer FAQ	~100	30	100

Questions (130 per dataset: 30 Dev for parameter tuning, 100 Test for locked evaluation):
- Real human queries from benchmark evaluation sets
- Certified third-party ground-truth relevance judgments (qrels)
- Exactly 100 test queries evaluated in Table 1 for clean, un-snooped reporting

Anti-bias steps:

Have at least one other person write or rewrite about 30% of the questions, or generate paraphrases with an LLM and check them by hand.
Each question must be answerable only from that dataset.
Split questions into dev (30%) and test (70%). Tune on dev only.
Allow more than one correct chunk where the answer appears in several places.

JSON format:

json
{
  "dataset": "ecommerce",
  "chunks": [{"id": "c1", "text": "..."}],
  "questions": [
    {"id": "q1", "question": "What is the fee for the web course?",
     "ground_truth_chunks": ["c1"], "type": "exact", "split": "test"}
  ]
}
6. Metrics
Recall@3 and MRR (retrieval quality)
Answer accuracy (0-1): judged by a stronger LLM and checked by hand on a sample of at least 50 answers, with agreement reported
Abstention precision / recall on out-of-scope questions (optional gate in System B: refuse when the top BM25 score is below a threshold tuned on dev)
Latency: retrieval time and end-to-end time to first token, median and 95th percentile, with cold start and warm cache reported separately
Cost per 1,000 queries: embeddings + database + LLM tokens, with the pricing date recorded; also report token counts
Setup cost: indexing time, index size, bundle size and model download size sent to the browser
Complexity: lines of code, number of services and dependencies
7. Experiments
Accuracy: all systems on all three datasets. Table 1: Recall@3, MRR, answer accuracy, with 95% confidence intervals.
Latency and cost: Table 2 and a chart of accuracy versus cost.
Scale test (RQ3): grow D1 from 50 to 100, 300, 500, and 1,000 chunks by adding real distractor content (the other datasets and additional scraped pages, not dummy text). Keep the question set fixed. Plot recall against size for each system and mark the crossover.
Question-type breakdown: results for exact, paraphrase, multi-chunk, and out-of-scope questions separately.
Ablations: BM25 with and without stemming, k = 1, 2, 3, gate on versus off, and raw TF-IDF as a sparse retrieval comparison.
Does Recall@3 predict answer accuracy? Report the correlation across systems and question types.
8. Statistical plan
Compare systems per question (paired), not only by averages.
Use McNemar's test for correct/incorrect outcomes and a paired bootstrap (1,000+ resamples) for confidence intervals.
Run each LLM generation at temperature 0 and repeat 3 times to check stability.
Report effect sizes and intervals, not just p-values. With 100 questions per dataset, a 5-point difference is often inside the noise, so say so.
9. Threats to validity (write these into the paper)
Questions written by the author may favor exact matches.
Three small datasets may not generalize to other sites or languages.
Results depend on the chosen embedding model, LLM, and BM25 settings.
LLM judging has bias, so a human-checked subset is included.
Latency depends on hardware and network, so describe the test setup.
Hosted prices and models change over time.
10. Timeline (21 days)
Days 1-4: build the three datasets, write questions, set up the dev/test split and a second person's question review.
Days 5-8: System B (BM25) and System D (full context), then System A (cloud vector).
Days 9-11: System C (browser embeddings) and optional hybrid.
Days 12-15: run experiments, collect numbers, tables, and charts.
Days 16-19: write the paper.
Days 20-21: polish, release repo and data, submit to arXiv.

The dataset step is the slowest part, so do not rush it.

11. Repository layout
data/ ecommerce.json, academic.json, business_faq.json
systems/ bm25.js, vector_cloud.py, vector_browser.js, full_context.js, hybrid.js
eval/ run_benchmark.py, metrics.py, stats.py, plots.py
results/ raw CSV logs, tables, figures
README.md with exact setup, model versions, pricing date, and how to reproduce
12. Paper outline (IEEE style, 6-8 pages)
Introduction: the long tail of small public sites, and the question
Related work: RAG, BM25 and dense retrieval, client-side retrieval, RAG evaluation
Methodology: datasets, systems, metrics, statistical plan
Experiments and results
Discussion: decision flowchart (when to use full context, BM25, hybrid, or vectors)
Limitations and future work
Conclusion
13. Related work to cite
Wang, Z. J. and Chau, D. H. (2024). MeMemo: On-device Retrieval Augmentation for Private and Personalized Text Generation. SIGIR 2024. The closest existing tool: in-browser vector search. Your paper asks whether vectors are needed at all.
Salemi, A. and Zamani, H. (2024). Evaluating Retrieval Quality in Retrieval-Augmented Generation. SIGIR 2024.
Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
Thakur, N. et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. BM25 as a strong baseline.
Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.

Check each reference and add venue details before submitting.

14. Decision log
Final title: When Vector Databases Are Overkill: An Empirical Study of Zero-Vector Client-Side Retrieval for Small Web Knowledge Bases
Added after review: full-context baseline, hybrid option, tuned BM25, same embedding model for A and C, real distractors for the scale test, confidence intervals and paired tests, dev/test split, out-of-scope questions and abstention gate.
Revision 2: dropped Roman Urdu analysis (insufficient sample size), set judge LLM to GPT oss 120B, finalized datasets as e-commerce / academic institution / business service FAQ, added raw TF-IDF as ablation, increased paraphrase questions to 30%.
Revision 3: Replaced ad-hoc manual scraping and self-authored questions with peer-reviewed BEIR benchmarks (SciFact, NFCorpus, FiQA) downsampled to the small-corpus regime (50-500 chunks). Set evaluation questions to exactly 100 locked Test questions + 30 Dev questions per domain (130 total per dataset) to eliminate investigator bias and ensure 100% reproducibility.
Revision 4: Added live real-world website benchmark (HTMX docs, 100 chunks, 130 curated questions) alongside BEIR domains, expanded scale test up to 2,000 chunks, and switched generator LLM to `deepseek-v4.1-flash:free` (no TPM ceiling, enabling Full-Context System D evaluation) with `openai/gpt-oss-120b` as judge.
Next action: Run end-to-end generation (`src/e2e_runner.py`) and judge (`src/evaluation/judge.py`).
15. First-week checklist
[ ] Pick the three public sites and check their terms
[ ] Scrape and clean text into chunks of 150-250 words
[ ] Write 100 questions per dataset with ground-truth chunk IDs
[ ] Get a second person to write or review at least 30% of the questions
[ ] Split dev (30%) and test (70%)
[ ] Set up the repo and the JSON schema above
[ ] Implement BM25 (System B) and run it on the dev set