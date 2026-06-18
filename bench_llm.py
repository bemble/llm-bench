#!/usr/bin/env python3
"""
Generic local-LLM benchmark: speed + response accuracy.

Everything (engines, models, tests) is defined in bench_config.yaml, so adding
a new model or test never requires touching this file.

Usage:
    python3 bench_llm.py                      # run everything in the config
    python3 bench_llm.py --engine ollama      # only models on the ollama engine
    python3 bench_llm.py --category code      # only tests in a category
    python3 bench_llm.py --model "Ollama 4B"  # substring match on model name
    python3 bench_llm.py --list               # show what would run, then exit
    python3 bench_llm.py --selftest           # validate the harness, no server

Measured server-side (reliable numbers) where the engine reports them:
    - generation speed (tok/s)   decode phase, token by token
    - prefill speed   (tok/s)    prompt processing, whole prompt at once
    - total wall-clock time (client side)

Accuracy: each test carries `checks`; a response scores fraction-of-checks-passed.
Code tests are executed in a subprocess and graded on whether they actually run.

Outputs:
    bench_responses.txt   every full response, for eyeballing quality
    bench_results.csv     one row per (model, test): timings + score
No third-party deps except PyYAML (only if the config is .yaml; .json needs nothing).
"""

import sys
import os
import json
import csv
import time
import argparse
import statistics
import subprocess
import tempfile
import re
import urllib.request
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "bench_config.yaml")
DEFAULT_ENV = os.path.join(HERE, ".env")
RESULTS_DIR = os.path.join(HERE, "results")   # one .csv + one .txt per model


def slugify(name):
    """Filesystem-safe slug from a model name, e.g. 'Ollama 4B (MLX)' -> 'Ollama_4B_MLX'."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return s or "model"


# ============================================================================
# .env loader (tiny, no dependency). Loads KEY=VALUE lines next to this script
# into os.environ. A real environment variable always wins over the file.
# ============================================================================
def load_dotenv(path=DEFAULT_ENV):
    if not os.path.exists(path):
        return
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):       # allow `export KEY=value`
                line = line[len("export "):]
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                val = val[1:-1]                   # strip surrounding quotes
            os.environ.setdefault(key, val)       # don't override real env


# ============================================================================
# Config loading (YAML or JSON, chosen by extension)
# ============================================================================
def load_config(path):
    with open(path, "r") as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError:
            sys.exit("This config is YAML but PyYAML isn't installed.\n"
                     "  Fix: pip3 install -r requirements.txt   (or: pip3 install pyyaml)")
        return yaml.safe_load(text)
    return json.loads(text)


# ============================================================================
# Prompt builders (referenced from config by name)
# ============================================================================
def build_long_doc(n_sections=150, target_section=137):
    """A long synthetic document + a question, to force a large prefill while
    keeping generation short and constant."""
    lines = [
        f"Section {i}: This note covers topic {i}. It explains how item {i} "
        f"relates to item {i - 1} and item {i + 1}, and lists trade-offs for {i}."
        for i in range(1, n_sections + 1)
    ]
    document = "\n".join(lines)
    question = (f"\n\nBased on the document above, what does Section "
                f"{target_section} discuss? Answer in a single short sentence.")
    return document + question


PROMPT_BUILDERS = {"long_doc": build_long_doc}


def resolve_prompt(test):
    if "prompt" in test:
        return test["prompt"]
    spec = test["prompt_builder"]
    builder = PROMPT_BUILDERS[spec["name"]]
    return builder(**spec.get("args", {}))


# ============================================================================
# HTTP helper
# ============================================================================
def post_json(url, body, headers=None, timeout=600):
    data = json.dumps(body).encode("utf-8")
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ============================================================================
# Engine adapters -- each returns a normalized dict:
#   {gen_tps, prompt_tps, prompt_n, gen_n, wall, text}
# ============================================================================
def run_ollama(engine, model, prompt, cfg):
    options = {"num_predict": cfg["max_tokens"], "num_ctx": cfg["num_ctx"]}
    options.update(engine.get("options", {}))   # per-engine overrides
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": options,
    }
    # Reasoning models (qwen3.x, etc.) emit chain-of-thought into a separate
    # `thinking` field and only fill `content` once thinking ends -- which can
    # exhaust a small num_predict and leave `content` empty. Set `think: false`
    # on the engine to get a direct answer that fits the token budget.
    if "think" in engine:
        body["think"] = engine["think"]
    t0 = time.perf_counter()
    d = post_json(engine["url"], body, timeout=cfg["timeout"])
    wall = time.perf_counter() - t0
    gen_tps = (d["eval_count"] / (d["eval_duration"] / 1e9)
               if d.get("eval_duration") else None)
    prompt_tps = (d["prompt_eval_count"] / (d["prompt_eval_duration"] / 1e9)
                  if d.get("prompt_eval_duration") else None)
    msg = d.get("message", {})
    content = msg.get("content", "") or ""
    thinking = msg.get("thinking", "") or ""
    # Fall back to the thinking text so the response is never silently blank;
    # prefix a marker so it's obvious the model never produced a final answer.
    if not content.strip() and thinking.strip():
        content = "[no final answer -- thinking only; raise max_tokens or set " \
                  "think:false]\n\n[thinking]\n" + thinking
    return {
        "gen_tps": gen_tps,
        "prompt_tps": prompt_tps,
        "prompt_n": d.get("prompt_eval_count"),
        "gen_n": d.get("eval_count"),
        "wall": wall,
        "text": content,
    }


def run_lemonade(engine, model, prompt, cfg):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "max_tokens": cfg["max_tokens"],
    }
    t0 = time.perf_counter()
    d = post_json(engine["url"], body, timeout=cfg["timeout"])
    wall = time.perf_counter() - t0
    tim = d.get("timings", {})
    msg = (d.get("choices") or [{}])[0].get("message", {})
    return {
        "gen_tps": tim.get("predicted_per_second"),
        "prompt_tps": tim.get("prompt_per_second"),
        "prompt_n": tim.get("prompt_n"),
        "gen_n": tim.get("predicted_n"),
        "wall": wall,
        "text": msg.get("content", ""),
    }


def run_openai(engine, model, prompt, cfg):
    """Generic OpenAI-compatible /v1/chat/completions (llama.cpp, LM Studio, vLLM).
    These usually don't return token timings, so tok/s is derived from usage +
    wall time (less precise than server-side numbers but still useful)."""
    headers = {}
    # key from env var (preferred) or inline config value
    api_key = os.environ.get(engine["api_key_env"]) if engine.get("api_key_env") \
        else engine.get("api_key")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "max_tokens": cfg["max_tokens"],
    }
    t0 = time.perf_counter()
    d = post_json(engine["url"], body, headers=headers, timeout=cfg["timeout"])
    wall = time.perf_counter() - t0
    usage = d.get("usage", {})
    gen_n = usage.get("completion_tokens")
    msg = (d.get("choices") or [{}])[0].get("message", {})
    return {
        "gen_tps": (gen_n / wall) if gen_n else None,   # approx (client-side)
        "prompt_tps": None,
        "prompt_n": usage.get("prompt_tokens"),
        "gen_n": gen_n,
        "wall": wall,
        "text": msg.get("content", ""),
    }


def run_anthropic(engine, model, prompt, cfg):
    """Anthropic Messages API (cloud reference). The API key is read from the
    env var named by `api_key_env` (default ANTHROPIC_API_KEY) -- never the
    config file. NOTE: this is a cloud endpoint, so gen tok/s is derived from
    output tokens / wall time and INCLUDES network latency -- treat speed as
    indicative only; the accuracy score is the comparable number here."""
    key_env = engine.get("api_key_env", "ANTHROPIC_API_KEY")
    api_key = os.environ.get(key_env)
    if not api_key:
        raise RuntimeError(f"env var {key_env} is not set (export your API key)")
    headers = {
        "x-api-key": api_key,
        "anthropic-version": engine.get("anthropic_version", "2023-06-01"),
    }
    body = {
        "model": model,
        "max_tokens": cfg["max_tokens"],
        "messages": [{"role": "user", "content": prompt}],
    }
    t0 = time.perf_counter()
    d = post_json(engine["url"], body, headers=headers, timeout=cfg["timeout"])
    wall = time.perf_counter() - t0
    usage = d.get("usage", {})
    gen_n = usage.get("output_tokens")
    text = "".join(b.get("text", "") for b in d.get("content", [])
                   if b.get("type") == "text")
    return {
        "gen_tps": (gen_n / wall) if gen_n else None,   # approx, includes network
        "prompt_tps": None,
        "prompt_n": usage.get("input_tokens"),
        "gen_n": gen_n,
        "wall": wall,
        "text": text,
    }


# Mock engine for --selftest: canned answers, no server.
_MOCK_ANSWERS = {}


def run_mock(engine, model, prompt, cfg):
    test_id = engine.get("_current_test_id")
    text = _MOCK_ANSWERS.get(test_id, "placeholder response.")
    return {"gen_tps": 100.0, "prompt_tps": 1000.0, "prompt_n": 10,
            "gen_n": 20, "wall": 0.01, "text": text}


RUNNERS = {
    "ollama": run_ollama,
    "lemonade": run_lemonade,
    "openai": run_openai,
    "anthropic": run_anthropic,
    "mock": run_mock,
}


# ============================================================================
# Accuracy checks
# ============================================================================
CODE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)


def extract_code(text):
    """Return the largest fenced code block, or the whole text if none."""
    blocks = CODE_BLOCK_RE.findall(text)
    if blocks:
        return max(blocks, key=len)
    return text


def count_sentences(text):
    parts = [p for p in re.split(r"[.!?]+", text) if p.strip()]
    return len(parts)


def check_keywords_all(text, values, **_):
    low = text.lower()
    return all(str(v).lower() in low for v in values)


def check_keywords_any(text, values, min=1, **_):
    low = text.lower()
    hits = sum(1 for v in values if str(v).lower() in low)
    return hits >= min


def check_regex(text, pattern, flags="", **_):
    f = re.IGNORECASE if "i" in flags else 0
    return re.search(pattern, text, f) is not None


def check_max_sentences(text, value, **_):
    return count_sentences(text) <= value


def check_min_words(text, value, **_):
    return len(text.split()) >= value


def check_max_words(text, value, **_):
    return len(text.split()) <= value


def check_python_exec(text, test, code_timeout=10, **_):
    """Run extracted code + the test asserts in a subprocess. Pass iff exit 0."""
    code = extract_code(text)
    program = code + "\n\n# ---- harness ----\n" + test + "\nprint('__BENCH_OK__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        proc = subprocess.run([sys.executable, path],
                              capture_output=True, text=True, timeout=code_timeout)
        return proc.returncode == 0 and "__BENCH_OK__" in proc.stdout
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(path)


CHECKERS = {
    "keywords_all": check_keywords_all,
    "keywords_any": check_keywords_any,
    "regex": check_regex,
    "max_sentences": check_max_sentences,
    "min_words": check_min_words,
    "max_words": check_max_words,
    "python_exec": check_python_exec,
}


def score_response(text, checks, cfg):
    """Return (score 0..1, list of (label, passed))."""
    if not checks:
        return None, []
    results = []
    for chk in checks:
        params = {k: v for k, v in chk.items() if k != "type"}
        if chk["type"] == "python_exec":
            params.setdefault("code_timeout", cfg["code_timeout"])
        try:
            passed = CHECKERS[chk["type"]](text, **params)
        except Exception as e:
            passed = False
            print(f"      [check error {chk['type']}: {e}]", flush=True)
        results.append((chk["type"], bool(passed)))
    score = sum(1 for _, p in results if p) / len(results)
    return score, results


# ============================================================================
# Formatting
# ============================================================================
def fmt(values, dec=1):
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.{dec}f}"
    return f"{statistics.mean(values):.{dec}f} +/- {statistics.pstdev(values):.{dec}f}"


def mean_or_none(values):
    return statistics.mean(values) if values else None


# ============================================================================
# Benchmark loop
# ============================================================================
def bench_one(runner, engine, model, test, cfg):
    prompt = resolve_prompt(test)
    engine = dict(engine)
    engine["_current_test_id"] = test["id"]

    print(f"    warmup ({cfg['warmup']} run(s), discarded -- model load happens here)...",
          flush=True)
    for _ in range(cfg["warmup"]):
        runner(engine, model, prompt, cfg)

    gens, prefills, walls, scores = [], [], [], []
    last = {}
    for i in range(cfg["iters"]):
        res = runner(engine, model, prompt, cfg)
        last = res
        if res["gen_tps"]:    gens.append(res["gen_tps"])
        if res["prompt_tps"]: prefills.append(res["prompt_tps"])
        walls.append(res["wall"])
        score, detail = score_response(res["text"], test.get("checks"), cfg)
        if score is not None:
            scores.append(score)
        g = f"{res['gen_tps']:.1f}" if res["gen_tps"] else "n/a"
        p = f"{res['prompt_tps']:.0f}" if res["prompt_tps"] else "n/a"
        s = f"{score*100:.0f}%" if score is not None else "n/a"
        print(f"    iter {i+1}/{cfg['iters']}: gen {g} tok/s | prefill {p} tok/s "
              f"| score {s}  ({res['wall']:.1f}s)", flush=True)

    return {
        "gens": gens, "prefills": prefills, "walls": walls, "scores": scores,
        "last": last, "prompt": prompt,
    }


def select(items, key, needle):
    if not needle:
        return items
    n = needle.lower()
    return [it for it in items if n in str(it.get(key, "")).lower()]


def main():
    ap = argparse.ArgumentParser(description="Generic local-LLM benchmark.")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--engine", help="filter models by engine name(s), "
                    "comma-separated (e.g. ollama,anthropic). Omit to run all.")
    ap.add_argument("--model", help="filter models by name substring")
    ap.add_argument("--category", help="filter tests by category")
    ap.add_argument("--list", action="store_true", help="list selection and exit")
    ap.add_argument("--selftest", action="store_true",
                    help="validate the harness with a mock engine (no server)")
    args = ap.parse_args()
    load_dotenv()   # pull API keys etc. from .env (real env vars still win)

    if args.selftest:
        return selftest(args.config)

    config = load_config(args.config)
    cfg = config["defaults"]
    engines = config["engines"]

    models = config["models"]
    if args.engine:
        wanted = {e.strip() for e in args.engine.split(",") if e.strip()}
        models = [m for m in models if m["engine"] in wanted]
    models = select(models, "name", args.model)

    tests = config["tests"]
    if args.category:
        tests = [t for t in tests if t.get("category") == args.category]

    if not models:
        sys.exit("No models match your filters.")
    if not tests:
        sys.exit("No tests match your filters.")

    if args.list:
        print("Models:")
        for m in models:
            print(f"  - {m['name']}  [{m['engine']}:{m['model']}]")
        print("Tests:")
        for t in tests:
            print(f"  - {t['id']}  ({t.get('category','-')}, "
                  f"{len(t.get('checks', []))} checks)")
        return

    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_rows = []      # kept only for the cross-model console summary
    written = []       # (csv_path, txt_path) per model that produced output

    for m in models:
        engine = engines[m["engine"]]
        runner = RUNNERS[engine["type"]]
        print(f"\n=== {m['name']}  ({engine['type']}:{m['model']}) ===", flush=True)
        model_rows = []
        responses = []
        for test in tests:
            print(f"  test [{test['id']}] ({test.get('category','-')}):", flush=True)
            try:
                r = bench_one(runner, engine, m["model"], test, cfg)
            except urllib.error.HTTPError as e:
                print(f"    [HTTP {e.code}] {e.read().decode('utf-8','ignore')[:200]}", flush=True)
                continue
            except urllib.error.URLError as e:
                print(f"    [connection failed: {e.reason}] is the server running?", flush=True)
                break  # server down -> skip rest of this model
            except Exception as e:
                print(f"    [failed] {e}", flush=True)
                continue

            gen = mean_or_none(r["gens"])
            prefill = mean_or_none(r["prefills"])
            wall = mean_or_none(r["walls"])
            score = mean_or_none(r["scores"])
            ptoks = r["last"].get("prompt_n")
            print(f"    -> generation : {fmt(r['gens'])} tok/s", flush=True)
            print(f"    -> prefill    : {fmt(r['prefills'], 0)} tok/s  (prompt = {ptoks} tokens)", flush=True)
            print(f"    -> wall total : {wall:.2f} s", flush=True)
            if score is not None:
                print(f"    -> accuracy   : {score*100:.0f}%", flush=True)

            row = {
                "model": m["name"], "engine": engine["type"], "test": test["id"],
                "category": test.get("category", ""),
                "gen_tps_mean": round(gen, 2) if gen else "",
                "gen_tps_std": round(statistics.pstdev(r["gens"]), 2) if len(r["gens"]) > 1 else "",
                "prefill_tps_mean": round(prefill, 1) if prefill else "",
                "prompt_tokens": ptoks or "",
                "wall_s_mean": round(wall, 2) if wall else "",
                "accuracy": round(score, 3) if score is not None else "",
            }
            model_rows.append(row)
            all_rows.append(row)
            responses.append((test["id"], r["last"].get("text", "")))

        # ---- write this model's own pair of files ----
        if model_rows:
            slug = slugify(m["name"])
            csv_path = os.path.join(RESULTS_DIR, f"{slug}.csv")
            txt_path = os.path.join(RESULTS_DIR, f"{slug}.txt")
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(model_rows[0].keys()))
                w.writeheader()
                w.writerows(model_rows)
            with open(txt_path, "w") as f:
                f.write(f"=== {m['name']}  ({engine['type']}:{m['model']}) ===\n")
                for test_id, text in responses:
                    f.write(f"\n\n########## {test_id} ##########\n")
                    f.write(text)
            written.append((csv_path, txt_path))
            print(f"  -> wrote {os.path.basename(csv_path)} + "
                  f"{os.path.basename(txt_path)}", flush=True)

    if all_rows:
        print_summary(all_rows)
        print(f"\nPer-model files in: {RESULTS_DIR}", flush=True)
        for csv_path, txt_path in written:
            print(f"  - {os.path.basename(csv_path)}, {os.path.basename(txt_path)}", flush=True)


def print_summary(rows):
    print("\n================ SUMMARY ================")
    hdr = f"{'model':<28}{'test':<20}{'gen t/s':>9}{'prefill':>9}{'wall s':>8}{'acc':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        acc = f"{int(r['accuracy']*100)}%" if r["accuracy"] != "" else "-"
        print(f"{r['model'][:27]:<28}{r['test'][:19]:<20}"
              f"{str(r['gen_tps_mean']):>9}{str(r['prefill_tps_mean']):>9}"
              f"{str(r['wall_s_mean']):>8}{acc:>6}")


# ============================================================================
# Self-test: exercise the whole pipeline (config, prompts, checks, code-exec)
# against a mock engine with canned answers. No server needed.
# ============================================================================
def selftest(config_path):
    global _MOCK_ANSWERS
    config = load_config(config_path)
    cfg = dict(config["defaults"])
    cfg["warmup"] = 0
    cfg["iters"] = 1

    # Canned answers crafted to PASS every check, to prove the harness scores them.
    _MOCK_ANSWERS = {
        "short-explain": "Unified memory is a single shared pool of RAM. The CPU "
                         "and GPU both access it directly. This avoids copying data.",
        "short-reason": "The ball costs $0.05.",
        "long-context": "Section 137 discusses topic 137 and its trade-offs.",
        "long-summary": "The 1816 eruption of Mount Tambora filled the air with ash. "
                        "It caused crop failures and the cold Year Without a Summer.",
        "code-fib": "```python\ndef fib(n):\n    \"\"\"First n Fibonacci numbers.\"\"\"\n"
                    "    out=[]\n    a,b=0,1\n    for _ in range(n):\n        out.append(a)\n"
                    "        a,b=b,a+b\n    return out\n```",
        "code-palindrome": "```python\nimport re\ndef is_palindrome(s):\n"
                           "    t=re.sub(r'[^a-z0-9]','',s.lower())\n    return t==t[::-1]\n```",
        "code-lru": "```python\nfrom collections import OrderedDict\n"
                    "class LRUCache:\n    def __init__(self,capacity):\n        self.cap=capacity\n"
                    "        self.d=OrderedDict()\n    def get(self,key):\n"
                    "        if key not in self.d: return -1\n        self.d.move_to_end(key)\n"
                    "        return self.d[key]\n    def put(self,key,value):\n"
                    "        if key in self.d: self.d.move_to_end(key)\n        self.d[key]=value\n"
                    "        if len(self.d)>self.cap: self.d.popitem(last=False)\n```",
        "code-interval-merge": "```python\ndef merge_intervals(intervals):\n"
                    "    if not intervals: return []\n    s=sorted(intervals)\n    out=[list(s[0])]\n"
                    "    for a,b in s[1:]:\n        if a<=out[-1][1]: out[-1][1]=max(out[-1][1],b)\n"
                    "        else: out.append([a,b])\n    return out\n```",
    }

    mock_engine = {"type": "mock"}
    failures = 0
    print("=== SELFTEST (mock engine, no server) ===")
    for test in config["tests"]:
        engine = dict(mock_engine)
        engine["_current_test_id"] = test["id"]
        prompt = resolve_prompt(test)
        res = run_mock(engine, "mock", prompt, cfg)
        score, detail = score_response(res["text"], test.get("checks"), cfg)
        ok = score == 1.0
        failures += 0 if ok else 1
        flag = "OK " if ok else "FAIL"
        print(f"  [{flag}] {test['id']:<22} score={score*100 if score is not None else 0:.0f}%  "
              f"checks={detail}")
    # also prove a BAD answer scores < 1 (checks actually discriminate)
    bad_score, _ = score_response("nope", config["tests"][0].get("checks"), cfg)
    print(f"  [neg ] bad answer to {config['tests'][0]['id']} scores "
          f"{bad_score*100:.0f}% (should be < 100%)")
    if failures or bad_score == 1.0:
        print(f"\nSELFTEST FAILED ({failures} canned answers didn't score 100%).")
        sys.exit(1)
    print("\nSELFTEST PASSED: config parses, prompts build, all check types work.")


if __name__ == "__main__":
    main()
