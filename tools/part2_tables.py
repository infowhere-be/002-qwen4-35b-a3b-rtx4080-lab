"""Rebuild the Part 2 (Tier 1, 28 Dec 2026) tables shown on the study page from the raw rows.

    python3 tools/part2_tables.py            # reads data/part2/runs/*/tier1.jsonl, data/part2/runs/*/answers and corpus/out/*.json

Every answer is scored again with the current scorer (corpus/score.py) from the saved raw answer, so a scorer fix reaches the
tables without a new run. Prints:
  1. accuracy per model and size: as scored during the run, with the current scorer, and without the INVALID_FORMAT answers;
  2. paired difference against Qwen4-35B-A3B (seed-clustered bootstrap 95 % CI, the same method as tier1_report.py);
  3. accuracy per question type (all sizes, 8K, 32K) and where Qwen4's extra correct answers come from, per type;
  4. the three-hop shortcut check: how often the last link of a chain can be found by its own words alone;
  5. long-text medians per model (time to first token, decode tok/s, wall time, GPU J per correct answer), with and without
     the answers that hit the output limit;
  6. the telemetry check of the accuracy stage (samples per second of each window, energy against mean power x time);
  7. the same-model ablation (gpt-oss-20b fully on the GPU vs experts off the GPU).
An INVALID_FORMAT answer counts as 0 correct everywhere unless a line says "without".
"""
import glob, json, math, os, re, statistics as st, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "corpus"), os.path.join(HERE, "remote"), HERE]
import score as scorer            # noqa: E402
import tier1_report as T          # noqa: E402

REF = "qwen4-iq4"
TYPES = ["direct", "distractor", "update", "hop", "count", "absent"]
SIZES = ("8k", "16k", "32k")
rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, "data/part2/runs/*/tier1.jsonl"))) for l in open(f) if l.strip()]
answers = {os.path.basename(f)[:-4]: open(f).read() for f in glob.glob(os.path.join(HERE, "data/part2/runs/*/answers/*.txt"))}
docs = {}


def doc(cell):
    if cell not in docs:
        docs[cell] = json.load(open(os.path.join(HERE, "corpus/out", cell + ".json")))
    return docs[cell]


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 2) if xs else None


acc = [r for r in rows if r.get("stage") == "T1A" and r.get("per_question")]
timed = {(r["model"], r["cell"]): r for r in rows if r.get("stage") == "T1A" and r.get("phase") == "timed"}
now = {}                                   # (model, cell) -> current scorer result on the saved answer
for r in acc:
    raw = answers.get(f"{r['model']}-{r['cell']}") or next(v for k, v in answers.items() if k.startswith(f"{r['model']}-{r['cell']}"))
    now[(r["model"], r["cell"])] = scorer.score(raw, doc(r["cell"])["questions"])
models = sorted({r["model"] for r in acc})


def pct(xs):
    return f"{100 * st.mean(xs) / 24:.1f}" if xs else "-"


print("== 1. accuracy % by model and size: as run / current scorer / current without INVALID_FORMAT (n)")
for m in models:
    out = []
    for sz in SIZES:
        v = [r for r in acc if r["model"] == m and r["size"] == sz]
        a = [r["correct"] for r in v]
        b = [now[(m, r["cell"])]["correct"] for r in v]
        c = [now[(m, r["cell"])]["correct"] for r in v if r["status"] == "OK"]
        out.append(f"{sz} {pct(a)}/{pct(b)}/{pct(c)} (n={len(a)}, invalid={len(a) - len(c)})")
    tot_a, tot_b = sum(r["correct"] for r in acc if r["model"] == m), sum(now[(m, r["cell"])]["correct"] for r in acc if r["model"] == m)
    print(m, " | ".join(out), f"| all {pct([now[(m, r['cell'])]['correct'] for r in acc if r['model'] == m])} "
          f"| total correct {tot_a} -> {tot_b} of {24 * sum(1 for r in acc if r['model'] == m)}")
flips = [(r["model"], r["cell"], q["id"], q["gold"], now[(r["model"], r["cell"])]["answers"][q["id"]])
         for r in acc for q in doc(r["cell"])["questions"]
         if now[(r["model"], r["cell"])]["per_question"][q["id"]] != r["per_question"][q["id"]]]
print(f"answers whose verdict changed with the current scorer: {len(flips)}")
for f in flips:
    print("  ", *f)

print("== 2. paired difference vs Qwen4-35B-A3B, points, seed-clustered bootstrap 95 % CI (current scorer)")
scores = {(r["model"], r["scenario"], r["size"], r["seed"]): now[(r["model"], r["cell"])]["correct"] / 24 for r in acc}
for m, d in sorted(T.decide_accuracy(scores, REF).items()):
    print(m, " | ".join(f"{k} {v['mean']:+.1f} [{v['lo']:+.1f}; {v['hi']:+.1f}]" for k, v in d.items()))

print("== 3. accuracy % by question type (current scorer, INVALID_FORMAT counted as wrong), and Qwen4's extra correct answers")
bt = defaultdict(lambda: [0, 0])
for r in acc:
    res = now[(r["model"], r["cell"])]
    for q in doc(r["cell"])["questions"]:
        for sz in (r["size"], "all"):
            k = (r["model"], sz, q["type"]); bt[k][0] += bool(res["per_question"][q["id"]]); bt[k][1] += 1
for sz in ("all", "8k", "32k"):
    print(sz, "model", *TYPES)
    for m in models:
        print(sz, m, *[f"{100 * bt[(m, sz, t)][0] / bt[(m, sz, t)][1]:.0f}" for t in TYPES])
print("extra correct answers of Qwen4 over each model, all 36 texts (total, then per type)")
for m in models:
    if m == REF:
        continue
    d = {t: bt[(REF, "all", t)][0] - bt[(m, "all", t)][0] for t in TYPES}
    print(m, sum(d.values()), d, "count+absent", d["count"] + d["absent"])

print("== 4. three-hop shortcut: the last link of the chain named by the question's own words, occurrences in the text")
LAST = {0: lambda s: " is famous for its ", 1: lambda s: " keeps a parrot called ", 3: lambda s: " was born on ",
        2: lambda s: " " + re.search(r"has exactly \d+ (.+)\.", s).group(1)}
hist = defaultdict(int)
for cell in sorted({r["cell"] for r in acc}):
    d = doc(cell); facts = {f["id"]: f for f in d["facts"]}
    for q in d["questions"]:
        if q["type"] == "hop":
            hist[d["text"].count(LAST[q["chain"]](facts[q["evidence"][-1]]["sentence"]))] += 1
print(f"hop questions: {sum(hist.values())}; occurrences of the last link's predicate -> questions: {dict(hist)}")

print("== 5. long-text medians per model: n, ttft_s, decode_tps, wall_s, GPU J per correct (current scorer) "
      "| the same with the output-limit answers included")
for m in models:
    def line(v):
        j = [r["energy_j"] / now[(m, r["cell"])]["correct"] if now[(m, r["cell"])]["correct"] else math.inf for r in v if r.get("energy_j")]
        return (len(v), med([r.get("ttft_s") for r in v]), med([r.get("decode_tps") for r in v]), med([r.get("wall_s") for r in v]),
                round(st.median(j), 1) if j else None)
    every = [r for r in acc if r["model"] == m]
    print(m, *line([r for r in every if r["status"] == "OK"]), "|", *line(every),
          "| output limit hit:", sum(1 for r in every if r.get("output_limit_hit")))

print("== 6. telemetry of the accuracy stage: samples per second of window (min, max) and J per correct vs mean power x wall time")
for m in models:
    v = [(r, timed[(m, r["cell"])]) for r in acc if r["model"] == m and r["status"] == "OK" and (m, r["cell"]) in timed]
    rate = [t["gpu_samples"] / t["wall_s"] for _, t in v]
    alt = [t["power_mean_w"] * t["wall_s"] / now[(m, r["cell"])]["correct"] for r, t in v if now[(m, r["cell"])]["correct"]]
    print(m, f"{min(rate):.2f}-{max(rate):.2f} samples/s", "J/correct", med([r["energy_j"] / now[(m, r["cell"])]["correct"]
          for r, _ in v if now[(m, r["cell"])]["correct"]]), "vs power x time", med(alt))
dense = sorted(((round(r["gpu_samples"] / r["wall_s"], 2), r["stage"], r.get("concurrency") or 1, r["wall_s"], r["gpu_samples"])
                for r in rows if r.get("gpu_samples") and r.get("wall_s")), key=lambda x: x[0])[-3:]
print("densest windows of the battery (samples/s, stage, users, wall_s, samples):", dense)

print("== 7. same-model ablation (T1E): decode_tps, prefill_tps, ttft_s, wall_s, J/1k tokens, PCIe rx MB/s")
e = [r for r in rows if r.get("stage") == "T1E" and r.get("decode_tps") and r.get("workload")]
for m in sorted({r["model"] for r in e}):
    v = [r for r in e if r["model"] == m]
    print(m, len(v), *[med([x.get(f) for x in v]) for f in ("decode_tps", "prefill_tps", "ttft_s", "wall_s", "j_per_1k_tokens", "pcie_rx_mean_mbs")])
