#!/usr/bin/env python3
"""
Build a self-contained HTML dashboard from the benchmark CSVs.

Reads every results/*.csv produced by bench_llm.py and writes a single
results/dashboard.html with three interactive charts (Chart.js via CDN):

  1. Generation speed by model      (mean tok/s, one bar per model)
  2. Accuracy by category           (grouped bars: category x model)
  3. Speed vs accuracy              (scatter: one point per model)

No third-party Python dependency -- pure standard library. The HTML pulls
Chart.js from a CDN, so open it with an internet connection (or vendor the
library locally if you need it offline).

Usage:
    python3 make_graphs.py
    python3 make_graphs.py --results-dir results --out results/dashboard.html
"""

import os
import csv
import json
import glob
import argparse
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def fnum(x):
    """Parse a CSV cell to float, or None if blank/non-numeric."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_rows(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return rows


def aggregate(rows):
    """Build the data structures the charts need, generically over whatever
    models / categories appear in the CSVs."""
    models, categories = [], []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
        cat = r.get("category", "") or "(uncategorized)"
        if cat not in categories:
            categories.append(cat)

    # mean generation tok/s per model (skip blanks, e.g. cloud prefill)
    gen_by_model = {}
    acc_by_model = {}
    acc_by_model_cat = {m: {} for m in models}
    tmp_speed = {m: [] for m in models}
    tmp_acc = {m: [] for m in models}
    tmp_acc_cat = {m: {c: [] for c in categories} for m in models}

    for r in rows:
        m = r["model"]
        cat = r.get("category", "") or "(uncategorized)"
        g = fnum(r.get("gen_tps_mean"))
        a = fnum(r.get("accuracy"))
        if g is not None:
            tmp_speed[m].append(g)
        if a is not None:
            tmp_acc[m].append(a)
            tmp_acc_cat[m][cat].append(a)

    for m in models:
        gen_by_model[m] = round(statistics.mean(tmp_speed[m]), 1) if tmp_speed[m] else None
        acc_by_model[m] = round(statistics.mean(tmp_acc[m]) * 100, 1) if tmp_acc[m] else None
        for c in categories:
            vals = tmp_acc_cat[m][c]
            acc_by_model_cat[m][c] = round(statistics.mean(vals) * 100, 1) if vals else None

    return {
        "models": models,
        "categories": categories,
        "gen_by_model": gen_by_model,
        "acc_by_model": acc_by_model,
        "acc_by_model_cat": acc_by_model_cat,
    }


# Distinct, color-blind-friendly-ish palette; cycles if there are many models.
PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2",
           "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local LLM benchmark</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; margin: 0; padding: 24px;
          background: #fafafa; color: #1d1d1f; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  .sub {{ color: #6e6e73; margin: 0 0 24px; font-size: 14px; }}
  .grid {{ display: grid; gap: 24px; grid-template-columns: 1fr; max-width: 980px; }}
  .card {{ background: #fff; border: 1px solid #e5e5ea; border-radius: 12px;
           padding: 18px 20px; box-shadow: 0 1px 3px rgba(0,0,0,.04); }}
  .card h2 {{ font-size: 15px; margin: 0 0 14px; font-weight: 600; }}
  .chart-wrap {{ position: relative; height: 340px; }}
  .note {{ color:#6e6e73; font-size:12px; margin-top:10px; }}
  footer {{ color:#9a9a9e; font-size:12px; margin-top:24px; }}
</style>
</head>
<body>
  <h1>Local LLM benchmark</h1>
  <p class="sub">{model_count} models &middot; {test_count} tests &middot; generated from results/*.csv</p>
  <div class="grid">
    <div class="card">
      <h2>Generation speed by model (mean tok/s, higher = faster)</h2>
      <div class="chart-wrap"><canvas id="speed"></canvas></div>
    </div>
    <div class="card">
      <h2>Accuracy by category (% of checks passed)</h2>
      <div class="chart-wrap"><canvas id="accuracy"></canvas></div>
    </div>
    <div class="card">
      <h2>Speed vs accuracy (top-right is best)</h2>
      <div class="chart-wrap"><canvas id="scatter"></canvas></div>
      <p class="note">Note: cloud models (Claude, Mistral) include network latency,
      so their tok/s is approximate and not comparable to local decode speed.</p>
    </div>
  </div>
  <footer>Built by make_graphs.py</footer>

<script>
const DATA = {data_json};
const PALETTE = {palette_json};
const color = i => PALETTE[i % PALETTE.length];

// ---- 1. speed by model ----
new Chart(document.getElementById('speed'), {{
  type: 'bar',
  data: {{
    labels: DATA.models,
    datasets: [{{
      label: 'mean tok/s',
      data: DATA.models.map(m => DATA.gen_by_model[m]),
      backgroundColor: DATA.models.map((_, i) => color(i)),
    }}]
  }},
  options: {{
    indexAxis: 'y', responsive: true, maintainAspectRatio: false,
    plugins: {{ legend: {{ display: false }} }},
    scales: {{ x: {{ title: {{ display: true, text: 'tokens / second' }} }} }}
  }}
}});

// ---- 2. accuracy by category ----
new Chart(document.getElementById('accuracy'), {{
  type: 'bar',
  data: {{
    labels: DATA.categories,
    datasets: DATA.models.map((m, i) => ({{
      label: m,
      data: DATA.categories.map(c => DATA.acc_by_model_cat[m][c]),
      backgroundColor: color(i),
    }}))
  }},
  options: {{
    responsive: true, maintainAspectRatio: false,
    scales: {{ y: {{ beginAtZero: true, max: 100,
               title: {{ display: true, text: 'accuracy %' }} }} }}
  }}
}});

// ---- 3. speed vs accuracy scatter ----
new Chart(document.getElementById('scatter'), {{
  type: 'scatter',
  data: {{
    datasets: DATA.models.map((m, i) => ({{
      label: m,
      data: [{{ x: DATA.gen_by_model[m], y: DATA.acc_by_model[m] }}],
      backgroundColor: color(i), pointRadius: 7, pointHoverRadius: 9,
    }}))
  }},
  options: {{
    responsive: true, maintainAspectRatio: false,
    plugins: {{ tooltip: {{ callbacks: {{
      label: ctx => `${{ctx.dataset.label}}: ${{ctx.parsed.x}} tok/s, ${{ctx.parsed.y}}% acc`
    }} }} }},
    scales: {{
      x: {{ title: {{ display: true, text: 'mean generation tok/s' }} }},
      y: {{ beginAtZero: true, max: 100, title: {{ display: true, text: 'mean accuracy %' }} }}
    }}
  }}
}});
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Build an HTML dashboard from benchmark CSVs.")
    ap.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--out", default=None, help="output HTML path (default: <results-dir>/dashboard.html)")
    args = ap.parse_args()

    out = args.out or os.path.join(args.results_dir, "dashboard.html")
    rows = load_rows(args.results_dir)
    if not rows:
        raise SystemExit(f"No CSVs found in {args.results_dir}. Run bench_llm.py first.")

    agg = aggregate(rows)
    test_count = len({r["test"] for r in rows})
    html = HTML_TEMPLATE.format(
        data_json=json.dumps(agg),
        palette_json=json.dumps(PALETTE),
        model_count=len(agg["models"]),
        test_count=test_count,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write(html)

    print(f"Wrote {out}")
    print(f"  {len(agg['models'])} models, {test_count} tests, "
          f"{len(agg['categories'])} categories")
    for m in agg["models"]:
        g = agg["gen_by_model"][m]
        a = agg["acc_by_model"][m]
        print(f"  - {m}: {g if g is not None else 'n/a'} tok/s, "
              f"{a if a is not None else 'n/a'}% acc")


if __name__ == "__main__":
    main()
