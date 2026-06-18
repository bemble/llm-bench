#!/usr/bin/env python3
"""
Build a self-contained, tabbed HTML dashboard from the benchmark CSVs.

Reads every results/*.csv produced by bench_llm.py and writes a single
results/dashboard.html with a tab bar:

  Overall                -> speed by model, accuracy by category group, scatter
  <one tab per group>    -> accuracy by test, speed by model, and (for Data)
                            generated-code runtime, all filtered to that group

Fine-grained categories are folded into groups (General, Code, Data, ...). Pure
standard library; Chart.js loads from a CDN, so view it online.

Usage:
    python3 make_graphs.py
    python3 make_graphs.py --results-dir results --out results/dashboard.html
"""

import os
import csv
import json
import glob
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def group_of(category):
    """Fold a fine-grained category into a higher-level tab group."""
    c = (category or "").lower()
    if c.startswith("general"):
        return "General"
    if c.startswith("code") or c == "implementation":
        return "Code"
    if c.startswith("data"):
        return "Data"
    if c in ("reasoning", "knowledge"):
        return "Knowledge & reasoning"
    if c.startswith("instruction"):
        return "Instruction-following"
    return category or "Other"


def load_rows(results_dir):
    out = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out.append({
                    "model": r.get("model", ""),
                    "test": r.get("test", ""),
                    "category": r.get("category", ""),
                    "group": group_of(r.get("category", "")),
                    "gen_tps": fnum(r.get("gen_tps_mean")),
                    "accuracy": fnum(r.get("accuracy")),
                    "code_exec": fnum(r.get("code_exec_s_mean")),
                    "wall": fnum(r.get("wall_s_mean")),
                })
    return out


PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2",
           "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local LLM benchmark</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; margin: 0; padding: 24px;
         background: #fafafa; color: #1d1d1f; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  .sub { color: #6e6e73; margin: 0 0 18px; font-size: 14px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; border-bottom: 1px solid #e5e5ea;
          margin-bottom: 20px; }
  .tab { padding: 8px 14px; border: none; background: none; cursor: pointer;
         font-size: 14px; color: #6e6e73; border-bottom: 2px solid transparent; }
  .tab.active { color: #1d1d1f; font-weight: 600; border-bottom-color: #4e79a7; }
  .grid { display: grid; gap: 24px; grid-template-columns: 1fr; max-width: 980px; }
  .card { background: #fff; border: 1px solid #e5e5ea; border-radius: 12px;
          padding: 18px 20px; box-shadow: 0 1px 3px rgba(0,0,0,.04); }
  .card h2 { font-size: 15px; margin: 0 0 14px; font-weight: 600; }
  .chart-wrap { position: relative; height: 340px; }
  .note { color:#6e6e73; font-size:12px; margin-top:10px; }
  footer { color:#9a9a9e; font-size:12px; margin-top:24px; }
</style>
</head>
<body>
  <h1>Local LLM benchmark</h1>
  <p class="sub">__MODEL_COUNT__ models &middot; __TEST_COUNT__ tests &middot; generated from results/*.csv</p>
  <div class="tabs" id="tabs"></div>
  <div class="grid" id="content"></div>
  <footer>Built by make_graphs.py</footer>

<script>
const DATA = __DATA__;
const PALETTE = __PALETTE__;
const colorFor = m => PALETTE[DATA.models.indexOf(m) % PALETTE.length];

function mean(arr){
  const a = arr.filter(x => x !== null && x !== undefined && !isNaN(x));
  return a.length ? a.reduce((x,y)=>x+y,0)/a.length : null;
}
const pct = v => v === null ? null : +(v*100).toFixed(1);

let charts = [];
function reset(){ charts.forEach(c => c.destroy()); charts = [];
  document.getElementById('content').innerHTML = ''; }

function card(title){
  const c = document.getElementById('content');
  const d = document.createElement('div'); d.className = 'card';
  d.innerHTML = `<h2>${title}</h2><div class="chart-wrap"><canvas></canvas></div>`;
  c.appendChild(d); return d.querySelector('canvas');
}
function note(text){
  const last = document.querySelectorAll('#content .card');
  const p = document.createElement('p'); p.className = 'note'; p.textContent = text;
  last[last.length-1].appendChild(p);
}

function barH(title, labels, data, axis){
  charts.push(new Chart(card(title), {
    type:'bar',
    data:{labels, datasets:[{data, backgroundColor: labels.map(colorFor)}]},
    options:{indexAxis:'y', responsive:true, maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{x:{title:{display:true,text:axis}, beginAtZero:true}}}
  }));
}
function groupedBar(title, labels, perModel, axis, max){
  const datasets = DATA.models.map(m => ({label:m, backgroundColor:colorFor(m),
    data: labels.map(l => perModel(m, l))}));
  charts.push(new Chart(card(title), {
    type:'bar', data:{labels, datasets},
    options:{responsive:true, maintainAspectRatio:false,
      scales:{y:{beginAtZero:true, max:max, title:{display:true,text:axis}}}}
  }));
}
function scatter(title, rows){
  rows = rows || DATA.rows;
  const datasets = DATA.models.map(m => {
    const rs = rows.filter(r => r.model===m);
    return {label:m, backgroundColor:colorFor(m), pointRadius:7, pointHoverRadius:9,
      data:[{x: mean(rs.map(r=>r.gen_tps)), y: pct(mean(rs.map(r=>r.accuracy)))}]};
  });
  charts.push(new Chart(card(title), {
    type:'scatter', data:{datasets},
    options:{responsive:true, maintainAspectRatio:false,
      plugins:{tooltip:{callbacks:{label:ctx=>
        `${ctx.dataset.label}: ${ctx.parsed.x?.toFixed?.(1)} tok/s, ${ctx.parsed.y}% acc`}}},
      scales:{x:{title:{display:true,text:'mean generation tok/s'}, beginAtZero:true},
              y:{beginAtZero:true, max:100, title:{display:true,text:'mean accuracy %'}}}}
  }));
}

function renderOverall(){
  barH('Generation speed by model (mean tok/s, higher = faster)',
       DATA.models, DATA.models.map(m => {
         const v = mean(DATA.rows.filter(r=>r.model===m).map(r=>r.gen_tps));
         return v===null?null:+v.toFixed(1); }), 'tokens / second');
  groupedBar('Accuracy by category group (%)', DATA.groups,
    (m,g)=>pct(mean(DATA.rows.filter(r=>r.model===m&&r.group===g).map(r=>r.accuracy))),
    'accuracy %', 100);
  scatter('Speed vs accuracy (top-right is best)', DATA.rows);
  note('Cloud models (Claude, Mistral) include network latency, so their tok/s is approximate.');
}

function renderGroup(g){
  const rows = DATA.rows.filter(r => r.group===g);
  const tests = [...new Set(rows.map(r=>r.test))];
  groupedBar(`Accuracy by test — ${g} (%)`, tests,
    (m,t)=>{ const r=rows.find(x=>x.model===m&&x.test===t);
             return r ? pct(r.accuracy) : null; }, 'accuracy %', 100);
  barH(`Generation speed — ${g} (mean tok/s)`, DATA.models,
    DATA.models.map(m=>{ const v=mean(rows.filter(r=>r.model===m).map(r=>r.gen_tps));
                         return v===null?null:+v.toFixed(1); }), 'tokens / second');
  if (rows.some(r => r.code_exec !== null)){
    barH(`Generated-code runtime — ${g} (seconds, lower = faster)`, DATA.models,
      DATA.models.map(m=>{ const v=mean(rows.filter(r=>r.model===m).map(r=>r.code_exec));
                           return v===null?null:+v.toFixed(3); }), 'seconds');
    note('Time for the model\'s generated code to run (e.g. crossing the 50k-row CSVs).');
  }
  scatter(`Speed vs accuracy — ${g} (top-right is best)`, rows);
}

const TABS = ['Overall', ...DATA.groups];
function show(tab){
  document.querySelectorAll('.tab').forEach(b =>
    b.classList.toggle('active', b.dataset.tab===tab));
  reset();
  if (tab==='Overall') renderOverall(); else renderGroup(tab);
}
const tabBar = document.getElementById('tabs');
TABS.forEach(t => {
  const b = document.createElement('button');
  b.className='tab'; b.dataset.tab=t; b.textContent=t;
  b.onclick=()=>show(t); tabBar.appendChild(b);
});
show('Overall');
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Build a tabbed HTML dashboard from benchmark CSVs.")
    ap.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or os.path.join(args.results_dir, "dashboard.html")
    rows = load_rows(args.results_dir)
    if not rows:
        raise SystemExit(f"No CSVs found in {args.results_dir}. Run bench_llm.py first.")

    models, groups = [], []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
        if r["group"] not in groups:
            groups.append(r["group"])
    data = {"models": models, "groups": groups, "rows": rows}
    tests = len({r["test"] for r in rows})

    html = (TEMPLATE
            .replace("__DATA__", json.dumps(data))
            .replace("__PALETTE__", json.dumps(PALETTE))
            .replace("__MODEL_COUNT__", str(len(models)))
            .replace("__TEST_COUNT__", str(tests)))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write(html)

    print(f"Wrote {out}")
    print(f"  {len(models)} models, {tests} tests, tabs: Overall + {', '.join(groups)}")


if __name__ == "__main__":
    main()
