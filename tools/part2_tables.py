"""Rebuild the Part 2 (Tier 1, 28 Dec 2026) tables shown on the study page from the raw rows.

    python3 tools/part2_tables.py            # reads data/part2/runs/*/tier1.jsonl and corpus/out/*.json

Prints: accuracy per model and size (with and without INVALID_FORMAT answers), accuracy per question type at 8K and
32K, per-model medians on the long-text stage (time to first token, decode tok/s, wall time) and the same-model
ablation (gpt-oss-20b fully on the GPU vs experts off the GPU).
"""
import glob, json, os, statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for f in glob.glob(os.path.join(HERE, "data/part2/runs/*/tier1.jsonl")) for l in open(f)]
docs = {}

def doc(cell):
    if cell not in docs:
        docs[cell] = json.load(open(os.path.join(HERE, "corpus/out", cell + ".json")))
    return docs[cell]

def med(v, f):
    xs = [x[f] for x in v if isinstance(x.get(f), (int, float))]
    return round(st.median(xs), 2) if xs else None

acc = [r for r in rows if r.get("stage") == "T1A" and r.get("per_question")]
print("== accuracy % by model and size (all scored / without INVALID_FORMAT)")
for m in sorted({r["model"] for r in acc}):
    out = []
    for sz in ("8k", "16k", "32k"):
        a = [r["correct"] for r in acc if r["model"] == m and f"-{sz}-" in r["cell"]]
        b = [r["correct"] for r in acc if r["model"] == m and f"-{sz}-" in r["cell"] and r["status"] == "OK"]
        out.append(f"{sz} {100*st.mean(a)/24:.1f}/{100*st.mean(b)/24:.1f} (n={len(a)})")
    print(m, " | ".join(out))

print("== accuracy % by question type")
bt = defaultdict(lambda: [0, 0])
for r in acc:
    if r["status"] != "OK":
        continue
    sz = r["cell"].split("-")[1]
    for q in doc(r["cell"])["questions"]:
        k = (r["model"], sz, q["type"]); bt[k][0] += bool(r["per_question"].get(q["id"])); bt[k][1] += 1
types = ["direct", "distractor", "update", "hop", "count", "absent"]
for sz in ("8k", "32k"):
    print(sz, "model", *types)
    for m in sorted({k[0] for k in bt}):
        print(sz, m, *[f"{100*bt[(m, sz, t)][0]/bt[(m, sz, t)][1]:.0f}" if bt[(m, sz, t)][1] else "-" for t in types])

print("== long-text stage, medians per model: ttft_s, decode_tps, wall_s")
for m in sorted({r["model"] for r in acc}):
    v = [r for r in acc if r["model"] == m and r["status"] == "OK" and r.get("decode_tps")]
    print(m, len(v), med(v, "ttft_s"), med(v, "decode_tps"), med(v, "wall_s"))

print("== same-model ablation (T1E): decode_tps, prefill_tps, ttft_s, wall_s, J/1k tokens, PCIe rx MB/s")
e = [r for r in rows if r.get("stage") == "T1E" and r.get("decode_tps") and r.get("workload")]
for m in sorted({r["model"] for r in e}):
    v = [r for r in e if r["model"] == m]
    print(m, len(v), *[med(v, f) for f in ("decode_tps", "prefill_tps", "ttft_s", "wall_s", "j_per_1k_tokens", "pcie_rx_mean_mbs")])
