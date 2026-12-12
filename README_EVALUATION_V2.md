# AegisRAG Evaluation v2

This bundle expands the evaluation dataset using the 14-page *AI Engineering Days 1-6* guide and upgrades the two evaluation scripts.

## Included files and destinations

Copy these files into the existing project:

| Bundle file | Destination in `D:\AegisRAG` |
|---|---|
| `rag_eval_v2.json` | `evaluation\rag_eval.json` |
| `retrieval_eval_v2.json` | `evaluation\retrieval_eval.json` |
| `evaluate_graph_rag.py` | `evaluation\evaluate_graph_rag.py` |
| `evaluate_retrieval.py` | `evaluation\evaluate_retrieval.py` |
| `test_evaluation_metrics.py` | `tests\test_evaluation_metrics.py` |

Back up the four existing evaluation files before replacing them. The two v2 datasets retain the expected JSON schema and add `expected_facts` for manual answer review.

## Dataset scope

- Retrieval benchmark: 38 answerable questions.
- Graph RAG benchmark: 46 questions: 38 answerable and 8 intentionally unanswerable.
- Source labels use the printed page numbers in the 14-page guide.
- `expected_facts` are human-review criteria. They are not automatically converted into an answer-correctness score.

## Metric changes

### Retrieval evaluation

The upgraded retrieval evaluator measures page-level Recall@K, Precision@K, MRR, Hit Rate, and nDCG@K. Duplicate chunks from the same page are deduplicated for these page-level ranking metrics. It performs one warm-up request per endpoint and excludes those warm-up times from its averages.

### Graph RAG evaluation

The upgraded evaluator uses the production `analyze_answer_citations()` function, so citation checks follow the live validator's grouped-citation and structural-list-introduction behavior. It reports answerability confusion-matrix metrics, retrieved-page metrics, citation-ID/structure checks, page overlap, and latency.

The Graph RAG evaluator does **not** claim to automatically score semantic correctness. Expected facts are included in the JSON and CSV for manual review. The CSV has blank review columns for factual correctness, completeness, and citation entailment.

## How to install

After downloading and extracting the bundle, copy the files into the destinations above. Then run from `D:\AegisRAG` with the virtual environment active:

```powershell
python -m py_compile evaluation/evaluate_graph_rag.py evaluation/evaluate_retrieval.py tests/test_evaluation_metrics.py
python -m pytest tests/test_evaluation_metrics.py -v
python -m pytest -q
```

Keep the FastAPI server running before starting either live evaluator. Both scripts accept an optional `--limit N`; `--limit 0` (the default) runs the entire dataset.

## Run sequence

1. Run retrieval evaluation first. The full run makes 38 queries against each of the dense, hybrid, and reranked endpoints, plus one warm-up per endpoint (117 HTTP requests total). Use `--limit 8` for a smaller initial run (27 HTTP requests total).
2. Review the retrieval report and inspect cases with weak Recall@K or nDCG@K.
3. Run Graph RAG evaluation separately. The full run makes up to 46 live `/api/v1/graph-ask` calls, which invoke Gemini and may incur API usage and transient failures. Use `--limit 8` for an initial answerable-question smoke run; remove the limit for the full benchmark, including the eight unanswerable questions.
4. Inspect the generated `graph_rag_report.csv`. Manually score the answerable responses against `expected_facts`; do not treat answerability or citation-ID validity as answer correctness.

## Important limitations

- All labels are page-level and come from one 14-page study guide. Results are not evidence of general performance on arbitrary enterprise documents.
- Retrieval nDCG uses binary page relevance; no graded relevance labels are present.
- Page-level citation precision/recall are proxies. They do not prove that a cited passage entails a claim.
- A successful run should be repeated to measure variability. Do not change retrieval thresholds based on a single benchmark run.
