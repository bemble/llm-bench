# Vendored benchmark subsets

Each `*.jsonl` here is a fixed subset of a public benchmark, in the normalized
schema `bench_llm.py` reads:

- `humanevalplus.jsonl` — code, graded by running unit tests (`grader: code`)
- `mbppplus.jsonl` — code, graded by running unit tests (`grader: code`)
- `gsm8k.jsonl` — math, graded by numeric match (`grader: numeric`)
- `mmlu_pro.jsonl` — knowledge MCQ, graded by letter match (`grader: mc`)

**The files committed here are tiny DEMO placeholders** (ids prefixed `demo-`)
so the harness runs out of the box. Replace them with real, reproducible subsets:

```bash
pip install datasets
python3 ../fetch_datasets.py            # 20 items each, seed 0
```

Then commit the regenerated files. Because the subset is seeded, re-running with
the same `--n` / `--seed` reproduces the exact set.
