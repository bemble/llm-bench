#!/usr/bin/env python3
"""
Vendor fixed, reproducible subsets of the reference benchmarks into datasets/*.jsonl,
in the normalized schema that bench_llm.py consumes:

  code    : {"id", "prompt", "test"}     # grader runs generated code + test asserts
  numeric : {"id", "prompt", "answer"}   # GSM8K  -> last number in response compared
  mc      : {"id", "prompt", "answer"}   # MMLU-Pro -> chosen A-J letter compared

Run this ONCE on a machine with internet (it pulls from HuggingFace) to replace
the tiny demo files that ship in the repo:

    pip install datasets
    python3 fetch_datasets.py                 # 20 items each, seed 0 (reproducible)
    python3 fetch_datasets.py --n 50 --seed 1
    python3 fetch_datasets.py --only gsm8k mmlu_pro

Code items are validated (the canonical solution is executed against the tests)
and any that don't pass are dropped, so every vendored code task is gradeable.
Commit the resulting datasets/*.jsonl for reproducible, contamination-aware runs.
"""

import os
import re
import json
import random
import argparse
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "datasets")


def code_runs(setup_code, test_code, timeout=15):
    """True if `setup_code` (a working solution) passes `test_code`."""
    program = setup_code + "\n\n" + test_code + "\nprint('__OK__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True,
                           text=True, timeout=timeout)
        return p.returncode == 0 and "__OK__" in p.stdout
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(path)


def write_jsonl(name, rows):
    path = os.path.join(OUT_DIR, f"{name}.jsonl")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  wrote {path}  ({len(rows)} items)")


def sample(ds, n, seed):
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [ds[i] for i in idx[:n]]


# ---------------------------------------------------------------------------
def build_humaneval(n, seed):
    from datasets import load_dataset
    ds = load_dataset("evalplus/humanevalplus", split="test")
    rows, kept = [], 0
    for ex in sample(ds, n * 2, seed):       # oversample; some may be dropped
        ep = ex["entry_point"]
        test_full = ex["test"] + f"\n\ncheck({ep})"
        if not code_runs(ex["prompt"] + ex["canonical_solution"], test_full):
            continue
        rows.append({
            "id": ex["task_id"],
            "prompt": "Complete this Python function. Return the full function "
                      f"in a code block.\n\n```python\n{ex['prompt']}```",
            "test": test_full,
        })
        kept += 1
        if kept >= n:
            break
    return rows


def build_mbpp(n, seed):
    from datasets import load_dataset
    ds = load_dataset("evalplus/mbppplus", split="test")
    rows, kept = [], 0
    for ex in sample(ds, n * 2, seed):
        text = ex.get("prompt") or ex.get("text") or ""
        solution = ex.get("code", "")
        if "test_list" in ex and ex["test_list"]:
            setup = ex.get("test_setup_code", "") or ""
            test_str = setup + "\n" + "\n".join(ex["test_list"])
        else:
            test_str = ex.get("test", "")
        if not test_str.strip() or not code_runs(solution, test_str):
            continue
        first_assert = next((ln for ln in test_str.splitlines()
                             if ln.strip().startswith("assert")), "")
        rows.append({
            "id": str(ex.get("task_id", f"mbpp-{kept}")),
            "prompt": f"Write a Python function for this task. Return only code.\n"
                      f"Task: {text.strip()}\nIt must pass tests like: {first_assert.strip()}",
            "test": test_str,
        })
        kept += 1
        if kept >= n:
            break
    return rows


def build_gsm8k(n, seed):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for ex in sample(ds, n, seed):
        final = ex["answer"].split("####")[-1].strip().replace(",", "")
        rows.append({
            "id": f"gsm8k-{len(rows)}",
            "prompt": "Solve the problem. Show brief reasoning, then end with the "
                      f"final numeric answer.\n\n{ex['question']}",
            "answer": final,
        })
    return rows


def build_mmlu_pro(n, seed):
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = []
    for ex in sample(ds, n, seed):
        opts = ex["options"]
        lettered = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts))
        ans = ex["answer"] if isinstance(ex["answer"], str) else chr(65 + ex["answer_index"])
        rows.append({
            "id": f"mmlu-{ex.get('question_id', len(rows))}",
            "prompt": "Answer with the single letter of the correct option.\n\n"
                      f"{ex['question']}\n{lettered}\n\nAnswer:",
            "answer": ans.strip().upper(),
        })
    return rows


BUILDERS = {
    "humanevalplus": build_humaneval,
    "mbppplus": build_mbpp,
    "gsm8k": build_gsm8k,
    "mmlu_pro": build_mmlu_pro,
}


def main():
    ap = argparse.ArgumentParser(description="Vendor benchmark subsets to datasets/*.jsonl")
    ap.add_argument("--n", type=int, default=20, help="items per benchmark")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (reproducible)")
    ap.add_argument("--only", nargs="*", choices=list(BUILDERS),
                    help="only build these (default: all)")
    args = ap.parse_args()

    try:
        import datasets  # noqa: F401
    except ImportError:
        sys.exit("This needs the HuggingFace datasets library:\n  pip install datasets")

    os.makedirs(OUT_DIR, exist_ok=True)
    targets = args.only or list(BUILDERS)
    print(f"Vendoring {args.n} items/benchmark (seed {args.seed}) into {OUT_DIR}")
    for name in targets:
        print(f"- {name} ...")
        try:
            rows = BUILDERS[name](args.n, args.seed)
            if rows:
                write_jsonl(name, rows)
            else:
                print(f"  [warn] no items produced for {name}")
        except Exception as e:
            print(f"  [failed] {name}: {e}")
    print("Done. Commit datasets/*.jsonl to make runs reproducible.")


if __name__ == "__main__":
    main()
