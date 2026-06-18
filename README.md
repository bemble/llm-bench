# Local LLM benchmark

Measures, per model, **speed** (generation tok/s, prefill tok/s, wall time) and
**accuracy** (each test response is scored 0–100% against reference checks).
All models, engines, and tests live in `bench_config.yaml` — adding a new model
or test never requires editing Python.

## Run

```bash
python3 bench_llm.py                          # every model, all engines (sequential)
python3 bench_llm.py --engine ollama          # one engine
python3 bench_llm.py --engine ollama,anthropic # a subset of engines
python3 bench_llm.py --category code          # one test category
python3 bench_llm.py --model "27B"            # name substring
python3 bench_llm.py --list                   # preview selection, run nothing
python3 bench_llm.py --selftest               # validate the harness, no server needed
```

Models run **sequentially**, on purpose: two local models hitting the same
machine at once would compete for the GPU/CPU and corrupt the tok/s numbers.
Running everything in one invocation (the default) is the right way to compare —
each model gets the machine to itself in turn.

Outputs go to the `results/` folder, **one pair of files per model**:
`results/<model-slug>.csv` (one row per test: timings + accuracy) and
`results/<model-slug>.txt` (that model's full responses, for eyeballing). A
cross-model summary table also prints to the console.

## Setup

Requires Python 3. The only dependency is PyYAML (to read the config):

```bash
pip3 install -r requirements.txt
```

The harness code itself is pure standard library.

## Graphs

After a run, turn the CSVs into an interactive dashboard:

```bash
python3 make_graphs.py            # writes results/dashboard.html
```

Open `results/dashboard.html` in a browser. It's tabbed:

- **Overall** — generation speed by model, accuracy by category group, and a
  speed-vs-accuracy scatter (top-right is best).
- **One tab per group** (General, Code, Data, Knowledge & reasoning,
  Instruction-following, …) — accuracy by individual test, speed by model, and
  for Data the generated-code runtime chart (the 50k-CSV crossing time).

Fine categories are folded into groups by `group_of()` in `make_graphs.py` —
tweak that to regroup. It's a single self-contained file that reads whatever
`results/*.csv` exist; Chart.js loads from a CDN, so view it online (no extra
Python dependency). Override paths with `--results-dir` / `--out`.

## Publish to GitHub Pages

A workflow at `.github/workflows/pages.yml` rebuilds the dashboard from the
committed `results/*.csv` and deploys it to GitHub Pages. The benchmark runs on
*your* machine (CI can't reach your LAN Ollama or run local models); you commit
the CSVs and CI just renders + publishes them.

One-time setup:

1. Create a repo on GitHub and push this folder:

   ```bash
   git add -A && git commit -m "benchmark + dashboard"
   git branch -M main
   git remote add origin git@github.com:<you>/<repo>.git
   git push -u origin main
   ```

2. In the repo: **Settings → Pages → Build and deployment → Source = GitHub
   Actions**. (No branch to pick; the workflow handles it.)

After that, every push that changes `results/*.csv` (or `make_graphs.py`)
rebuilds and redeploys automatically; you can also trigger it from the **Actions**
tab via "Run workflow". The live URL appears in the Action's `deploy` step and
under Settings → Pages, typically `https://<you>.github.io/<repo>/`.

Normal update loop:

```bash
python3 bench_llm.py            # run benchmarks locally -> results/*.csv
git add results && git commit -m "new run" && git push   # CI redeploys
```

## Add a model

Edit the `models:` list in `bench_config.yaml`:

```yaml
  - name: Ollama 27B (MLX)
    engine: ollama          # must match a key under engines:
    model: qwen3.6:27b-mlx  # the tag/id the server knows
```

Engines (`ollama`, `lemonade`, `openai`, `anthropic`) define the endpoint URL and
adapter. The `openai` type works with any OpenAI-compatible server (llama.cpp,
LM Studio, vLLM) or hosted API — Mistral's cloud is wired up this way (see below).

### Claude (cloud reference)

The `anthropic` engine adds Claude as a quality ceiling to compare the local
models against. Set your key first (it is read from the env var, never the
config file):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python3 bench_llm.py --engine anthropic
```

Or put it in a `.env` file next to the script (loaded automatically — a real
shell env var still takes precedence):

```bash
cp .env.example .env        # then edit .env and paste your key
python3 bench_llm.py --engine anthropic
```

`.env` is git-ignored so your key won't be committed.

### Mistral (cloud reference)

Mistral's API is OpenAI-compatible, so it reuses the `openai` adapter. Set
`MISTRAL_API_KEY` (env var or `.env`) and run:

```bash
python3 bench_llm.py --engine mistral
```

The config uses `-latest` aliases (`mistral-large-latest`, `mistral-medium-latest`,
`mistral-small-latest`) which auto-track the current versions — currently Large 3,
Medium 3.1, and Small 4. Pin a dated id (e.g. `mistral-large-2512`) if you want a
fixed, reproducible target. Same speed caveat as Claude: it's a cloud endpoint, so
read the accuracy column, not tok/s.

**Rate limits.** Mistral's free tier is ~1 request/sec and trips HTTP 429. The
harness handles this two ways: a per-engine `request_delay` (set to `1.5`s on the
`mistral` engine — lower it on a paid tier, raise it if you still see 429s) paces
requests, and any 429/5xx is retried with exponential backoff (`max_retries`,
`retry_base_delay`, `retry_cap` in `defaults`, honoring a `Retry-After` header).
The same `request_delay` knob works on any engine.

Caveat: Claude runs in the cloud, so its tok/s includes network latency and is
**not** comparable to local decode speed — use the accuracy column for Claude,
not the speed columns. Swap model ids (`claude-haiku-4-5-...`, `claude-sonnet-4-6`,
`claude-opus-4-8`) as new releases land; current names are at docs.claude.com.

## Add a test

Each test has a `category`, a `prompt`, and `checks`. Categories in the shipped
config: `general-short`, `general-long`, `code`, `code-complex`, plus reference
benchmarks (`reasoning`, `knowledge`), instruction-following
(`instruction-following`), data manipulation (`data-csv` for write-code-to-
join-CSVs, `data-inline` for reasoning over inline tables, `data-csv-perf` for
crossing two large CSVs), and `implementation` (build a program from a spec).
Categories are free text — add your own and they show up automatically in the
dashboard.

### Large-CSV performance + generated-code runtime

`csv-cross-50k` measures how fast a model's *generated code* crosses two ~50k-row
CSV files, not just whether it's correct. The `python_exec` check supports
`copy_from: [paths]` (large fixtures copied into the run dir instead of inlined),
and if the test prints `__EXEC_SECONDS__=<t>` the harness records it as a new
`code_exec_s_mean` column. A hash join finishes in ~0.1s; a naive O(n²) scan
blows the `code_timeout` and scores 0 — so solution efficiency is visible.

Generate the fixtures first (they're git-ignored — too big to commit):

```bash
python3 make_csv_fixtures.py            # 50,000 rows each, seeded
python3 bench_llm.py --category data-csv-perf
```

### Implement-from-spec (`impl-pokemon`)

A complete plan for a small Pokémon-style battle engine (types, damage formula,
turn order, win condition) where **each requirement is a separate executable
check**, so accuracy = the fraction of the spec implemented correctly and "time
to implement" is the wall/tok-s (it uses a large `max_tokens`). To add your own
spec test: write an unambiguous, deterministic prompt and one `python_exec` check
per requirement. Keep a correct reference implementation as the selftest canned
answer so the spec and its test suite stay mutually consistent.

```yaml
  - id: my-test
    category: code
    prompt: |
      Write a Python function `add(a, b)` that returns their sum. Return only code.
    checks:
      - type: python_exec
        test: |
          assert add(2, 3) == 5
```

Check types:

| type | params | passes when |
|------|--------|-------------|
| `keywords_all` | `values: [...]` | all substrings present (case-insensitive) |
| `keywords_any` | `values: [...]`, `min: N` (default 1) | ≥ N substrings present |
| `forbidden` | `values: [...]` | none of the substrings appear |
| `ordering` | `values: [...]` | substrings appear in the given order |
| `regex` | `pattern: "..."`, `flags: i` | pattern matches |
| `max_sentences` | `value: N` | ≤ N sentences |
| `min_words` / `max_words` | `value: N` | word-count bound |
| `line_count` | `value: N` or `min`/`max` | non-empty line count |
| `bullet_count` | `value: N` | exactly N bullet/numbered lines |
| `starts_with` / `ends_with` | `value: "..."` | response starts/ends with the text |
| `json_valid` | `required_keys: [...]` (opt) | parses as a JSON object (with those keys) |
| `numeric` | `value: N` | the last number in the response equals N |
| `python_exec` | `test: \| <asserts>`, `files: {name: content}` (opt) | extracted code + asserts run with exit 0; `files` are written to the run dir first (e.g. CSV fixtures) |

A test's score is the fraction of its checks that pass; category and overall
scores are the means. `python_exec` extracts the largest fenced code block from
the response (or the whole text if none), appends your asserts, and runs it in a
subprocess with a timeout (`code_timeout` in `defaults:`).

## Reference benchmarks

Besides the hand-written prompts, the harness can run standard public benchmarks,
graded automatically:

| id | benchmark | category | grader |
|----|-----------|----------|--------|
| `humaneval` | HumanEval+ | code | runs unit tests (pass@1) |
| `mbpp` | MBPP+ | code | runs unit tests |
| `gsm8k` | GSM8K | reasoning | numeric match on the final number |
| `mmlu-pro` | MMLU-Pro | knowledge | the chosen A–J letter |

Each is a `dataset:` test in the config pointing at a vendored JSONL file. The
repo ships **tiny demo files** (ids prefixed `demo-`) so it runs immediately;
replace them with real, reproducible subsets:

```bash
pip install datasets
python3 fetch_datasets.py            # 20 items each, seed 0 (reproducible)
python3 bench_llm.py --category code # then run, e.g. just the code benchmarks
```

`fetch_datasets.py` pulls from HuggingFace, samples a seeded subset, validates
every code task (executes the reference solution against its tests, dropping any
that don't pass), and writes `datasets/*.jsonl`. Commit those for reproducibility.

Notes: dataset tests use a larger `max_tokens` and `iters: 1` (accuracy, not speed
variance — though tok/s is still recorded). The MMLU-Pro grader parses the answer
letter heuristically ("the answer is C", else the last lone A–J), which is good but
not perfect. HumanEval/MBPP saturate near the top for strong models; they separate
small local models well. LiveCodeBench/SWE-bench (contamination-resistant / real
repos) are deliberately out of scope — too heavy for a lightweight local runner.

## Notes on the numbers

- **Generation / prefill tok/s** come from the server's own timings for `ollama`
  and `lemonade` (reliable). The generic `openai` adapter has no server timings,
  so its gen tok/s is derived from token count ÷ wall time (approximate).
- `max_tokens` and `num_ctx` are fixed across all models so decode work is
  comparable. The `long-context` test ships a ~3–4k-token synthetic document to
  actually exercise prefill.
- The first `warmup` run per model is discarded (model load + cold caches).
