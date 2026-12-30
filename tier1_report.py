#!/usr/bin/env python3
"""TIER1_REPORT.md from the rows of every night of one Tier 1 battery (stdlib only, standalone: it runs with `python3 -I`).

usage: tier1_report.py --out DIR [--state state.json] [--ref qwen4-iq4] RUN_DIR [RUN_DIR ...]      (a run dir holds tier1.jsonl)

What is counted: only the rows of an attempt that ended in a `cell_done` row (a yielded, cut or failed-and-retried attempt is not data).
Accuracy: score rows; per model and size the mean over seeds of the per-seed mean (the seed is the cluster); paired difference against the
reference model = per seed, over the (scenario, size) cells both models have; bootstrap 95 % CI over the seeds (resampling seeds with replacement).
With six seeds the interval is wide: individual seed differences are printed too. A result whose interval includes 0 is `inconclusive`.
Crossover map: for every condition the winner on throughput, TTFT, wall time, accuracy and energy, with its advantage over the reference.
"""
import argparse
import json
import os
import random
import statistics
import sys
from collections import defaultdict

REF = "qwen4-iq4"
SCORED = ("OK", "INVALID_FORMAT", "TRUNCATED")
STAGE_NAMES = {"T1A": "accuracy on new texts", "T1B": "short requests", "T1C": "concurrency", "T1D": "MoE cache capacity and load mode",
               "T1E": "same-model MoE ablation"}


# ------------------------------------------------------------------------------------------------------------ loading
def load_rows(run_dirs):
    rows = []
    for d in run_dirs:
        path = os.path.join(d, "tier1.jsonl") if os.path.isdir(d) else d
        if not os.path.exists(path):
            continue
        for line in open(path):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def valid_rows(rows):
    """Data rows of the chosen attempt of every cell: the highest attempt with a terminal cell_done, else the highest attempt that has any
    cell_done. Returns (data_rows, cells) with cells = {cell_id: cell_done row}."""
    best = {}
    for r in rows:
        if r.get("phase") != "cell_done" or not r.get("cell_id"):
            continue
        cur = best.get(r["cell_id"])
        rank = (bool(r.get("terminal")), r.get("attempt", 0))
        if cur is None or rank > (bool(cur.get("terminal")), cur.get("attempt", 0)):
            best[r["cell_id"]] = r
    data = [r for r in rows if r.get("phase") in ("timed", "wave", "score") and r.get("cell_id") in best
            and r.get("attempt") == best[r["cell_id"]].get("attempt")]
    return data, best


# -------------------------------------------------------------------------------------------------------- statistics
def bootstrap_ci(values, n=10000, seed=7, level=0.95):
    """(mean, lo, hi) of the mean of `values` (one value per cluster/seed) resampled with replacement. lo/hi are None below 2 clusters."""
    values = [v for v in values if v is not None]
    if not values:
        return None, None, None
    m = statistics.mean(values)
    if len(values) < 2:
        return m, None, None
    rng, k = random.Random(seed), len(values)
    means = sorted(statistics.mean(values[rng.randrange(k)] for _ in range(k)) for _ in range(n))
    a = (1 - level) / 2
    return m, means[int(a * n)], means[min(n - 1, int((1 - a) * n))]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def fmt(x, nd=1, suffix=""):
    return "n/a" if x is None else f"{x:.{nd}f}{suffix}"


def paired_by_seed(scores, model, ref):
    """scores: {(model, scenario, size, seed): frac}. -> {seed: mean(frac_model - frac_ref)} over the cells both have."""
    per = defaultdict(list)
    for (m, scen, size, seed), v in scores.items():
        if m != model:
            continue
        r = scores.get((ref, scen, size, seed))
        if r is not None and v is not None:
            per[seed].append(v - r)
    return {s: statistics.mean(d) for s, d in per.items()}


# ------------------------------------------------------------------------------------------------------- accuracy
def accuracy_scores(data):
    scores, status = {}, defaultdict(lambda: defaultdict(int))
    for r in data:
        if r.get("stage") == "T1A" and r.get("phase") == "score":
            status[(r["model"], r.get("size"))][r["status"]] += 1
            if r["status"] in SCORED and r.get("frac") is not None:
                exact = r.get("total") and r.get("correct") is not None      # frac is rounded to 4 decimals: use the count
                scores[(r["model"], r["scenario"], r["size"], r["seed"])] = r["correct"] / r["total"] if exact else r["frac"]
    return scores, status


def decide_accuracy(scores, ref=REF):
    """-> {model: {size or 'all': dict(mean_diff_pts, lo, hi, per_seed, verdict)}} for the paired comparison with the reference."""
    out = {}
    models = sorted({k[0] for k in scores} - {ref})
    sizes = sorted({k[2] for k in scores}, key=lambda s: int(s[:-1]))
    for m in models:
        for size in sizes + ["all"]:
            sub = scores if size == "all" else {k: v for k, v in scores.items() if k[2] == size}
            per = paired_by_seed(sub, m, ref)
            if not per:
                continue
            seeds = sorted(per)
            mean, lo, hi = bootstrap_ci([per[s] * 100 for s in seeds])
            verdict = "n/a (one seed)" if lo is None else ("difference" if (lo > 0 or hi < 0) else "inconclusive (interval includes 0)")
            out.setdefault(m, {})[size] = dict(mean=mean, lo=lo, hi=hi, per_seed={s: per[s] * 100 for s in seeds}, verdict=verdict)
    return out


def accuracy_section(data, ref):
    scores, status = accuracy_scores(data)
    if not scores and not status:
        return ["No accuracy cells finished yet.", ""]
    L = []
    models = sorted({k[0] for k in status} | {k[0] for k in scores})
    sizes = sorted({k[1] for k in status if k[1]}, key=lambda s: int(s[:-1]))
    L += ["Accuracy = correct answers / 24 questions, mean over seeds of the per-seed mean over scenarios A-E. `n` = scored cells; NA = model "
          "context smaller than prompt + output; other statuses are listed in the status table.", "",
          "| model | " + " | ".join(f"{s.upper()} acc % (n, NA)" for s in sizes) + " | all sizes |", "|---|" + "---|" * (len(sizes) + 1)]
    for m in models:
        cells = []
        for size in sizes + ["all"]:
            sub = [(k, v) for k, v in scores.items() if k[0] == m and (size == "all" or k[2] == size)]
            by_seed = defaultdict(list)
            for k, v in sub:
                by_seed[k[3]].append(v)
            val = statistics.mean(statistics.mean(v) for v in by_seed.values()) * 100 if by_seed else None
            na = sum(c.get("NA_CONTEXT", 0) for (mm, ss), c in status.items() if mm == m and (size == "all" or ss == size))
            cells.append(f"{fmt(val)} ({len(sub)}, {na})" if (sub or na) else "no data")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    dec = decide_accuracy(scores, ref)
    L += ["", f"Paired difference against {ref} (percentage points, model minus reference), seed-clustered bootstrap 95 % CI "
          "(10,000 resamples of the seeds). Six clusters give a wide interval: the per-seed differences are shown.", "",
          "| model | size | mean diff | 95 % CI | per seed | verdict |", "|---|---|---:|---|---|---|"]
    for m, d in sorted(dec.items()):
        for size, r in d.items():
            ci = "n/a" if r["lo"] is None else f"[{r['lo']:+.1f}, {r['hi']:+.1f}]"
            L.append(f"| {m} | {size.upper() if size != 'all' else 'all'} | {r['mean']:+.1f} | {ci} | "
                     + ", ".join(f"{s}: {v:+.1f}" for s, v in r["per_seed"].items()) + f" | {r['verdict']} |")
    jc = defaultdict(list)
    for r in data:
        if r.get("stage") == "T1A" and r.get("j_per_correct") is not None:
            jc[r["model"]].append(r["j_per_correct"])
    if jc:
        L += ["", "Median GPU joules per correct answer (GPU-only, nvidia-smi power.draw over the request window): "
              + ", ".join(f"{m} {med(v):.0f}" for m, v in sorted(jc.items()))]
    hid = defaultdict(list)
    for r in data:
        if r.get("stage") == "T1A" and r.get("hidden_tokens") is not None:
            hid[r["model"]].append((r["hidden_tokens"], r.get("visible_tokens"), r.get("output_limit_hit")))
    for m, v in sorted(hid.items()):
        L.append(f"Hidden (reasoning) tokens, reported apart, {m}: median {med([a for a, _, _ in v]):.0f} hidden, "
                 f"{med([b for _, b, _ in v]):.0f} visible; output budget exhausted in {sum(1 for *_, x in v if x)} of {len(v)} answers.")
    return L + [""]


# --------------------------------------------------------------------------------------------------- crossover map
def winner_cell(vals, higher, ref):
    """vals {model: value}; text 'model value (advantage vs ref)'. Bold when the winner is not the reference."""
    vals = {m: v for m, v in vals.items() if v is not None}
    if not vals:
        return "-"
    w = (max if higher else min)(vals, key=vals.get)
    if w == ref or ref not in vals:
        return f"{w} {vals[w]:.3g}" + (" (ref)" if w == ref else "")
    adv = vals[w] / vals[ref] if higher else vals[ref] / vals[w]
    return f"**{w}** {vals[w]:.3g} ({adv:.2f}x ref)"


def by_condition(data, stage, key_fn, metrics):
    """-> {condition: {metric: {model: median value}}} for the data rows of a stage."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in data:
        if r.get("stage") != stage or r.get("status") not in ("OK", "INVALID_FORMAT", "TRUNCATED"):
            continue
        cond = key_fn(r)
        if cond is None:
            continue
        for name, fn in metrics.items():
            v = fn(r)
            if v is not None:
                out[cond][name][r["model"]].append(v)
    return {c: {n: {m: med(v) for m, v in d.items()} for n, d in ms.items()} for c, ms in out.items()}


def tps_wall(r):
    return r["gen_tokens"] / r["wall_s"] if r.get("gen_tokens") and r.get("wall_s") else None


def crossover_tables(data, ref):
    cols = [("throughput", True), ("TTFT", False), ("wall", False), ("accuracy", True), ("energy", False)]
    spec = {
        "T1A": (lambda r: (r["size"].upper(), r["scenario"]) if r.get("phase") == "score" else None,
                {"throughput": lambda r: r.get("decode_tps"), "TTFT": lambda r: r.get("ttft_s"), "wall": lambda r: r.get("wall_s"),
                 "accuracy": lambda r: r.get("frac"), "energy": lambda r: r.get("j_per_correct")}, "size, scenario", "J per correct answer"),
        "T1B": (lambda r: (f"in {r.get('input_tokens_target')}", f"out {r.get('output_tokens_target')}") if r.get("phase") == "timed" else None,
                {"throughput": tps_wall, "TTFT": lambda r: r.get("ttft_s"), "wall": lambda r: r.get("wall_s"), "accuracy": lambda r: None,
                 "energy": lambda r: r.get("j_per_1k_tokens")}, "input, output tokens", "J per 1k tokens"),
        "T1C": (lambda r: (f"c={r['concurrency']}", r.get("mix")) if r.get("phase") == "wave" else None,
                {"throughput": lambda r: r.get("agg_tps"), "TTFT": lambda r: r.get("mean_ttft_s"), "wall": lambda r: r.get("duration_s"),
                 "accuracy": lambda r: None, "energy": lambda r: r.get("j_per_1k_tokens")}, "concurrency, mixture", "J per 1k tokens"),
        "T1D": (lambda r: (f"cap {r.get('cache_label')}", f"{r.get('load_mode')}/{r.get('workload')}") if r.get("phase") == "timed" else None,
                {"throughput": lambda r: r.get("decode_tps"), "TTFT": lambda r: r.get("ttft_s"), "wall": lambda r: r.get("wall_s"),
                 "accuracy": lambda r: None, "energy": lambda r: r.get("j_per_1k_tokens")}, "capacity, mode/workload", "J per 1k tokens"),
        "T1E": (lambda r: ("ablation", r.get("workload")) if r.get("phase") == "timed" else None,
                {"throughput": lambda r: r.get("decode_tps"), "TTFT": lambda r: r.get("ttft_s"), "wall": lambda r: r.get("wall_s"),
                 "accuracy": lambda r: None, "energy": lambda r: r.get("j_per_1k_tokens")}, "placement, workload", "J per 1k tokens"),
    }
    L, inversions = [], {}
    for stage, (key_fn, metrics, label, ename) in spec.items():
        table = by_condition(data, stage, key_fn, metrics)
        if not table:
            continue
        stage_ref = ref if stage != "T1E" else "gpt-oss-20b"
        L += [f"### {stage} {STAGE_NAMES[stage]}", "", f"Condition = {label}. Medians over reps/seeds. Energy = {ename}. Bold = the winner is not "
              f"{stage_ref}; the factor is its advantage over {stage_ref}.", "",
              "| condition | " + " | ".join(c for c, _ in cols) + " |", "|---|" + "---|" * len(cols)]
        n_inv = 0
        for cond in sorted(table, key=lambda c: tuple(str(x) for x in c)):
            cells = [winner_cell(table[cond].get(c, {}), h, stage_ref) for c, h in cols]
            n_inv += sum(1 for x in cells if x.startswith("**"))
            L.append(f"| {' / '.join(map(str, cond))} | " + " | ".join(cells) + " |")
        inversions[stage] = n_inv
        L.append("")
    return L, inversions


# ----------------------------------------------------------------------------------------------------------- status
def status_section(cells, state):
    L = ["| stage | model | status counts (final cell status) |", "|---|---|---|"]
    by = defaultdict(lambda: defaultdict(int))
    for cid, r in cells.items():
        by[(r.get("stage"), r.get("model"))][r.get("status")] += 1
    for (s, m), c in sorted(by.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        L.append(f"| {s} | {m} | " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))) + " |")
    planned = (state or {}).get("planned") or {}
    if planned:
        done = defaultdict(int)
        for cid in (state or {}).get("done", {}):
            done[cid.split("|")[0]] += 1
        L += ["", "| stage | planned cells | finished (terminal) | pending |", "|---|---:|---:|---:|"]
        for s in sorted(planned):
            L.append(f"| {s} | {planned[s]} | {done.get(s, 0)} | {planned[s] - done.get(s, 0)} |")
    return L + [""]


def nights_section(rows, state):
    L = ["| night | run id | start of work | end reason | cells done (total) | pending | yields | request wall minutes |", "|---:|---|---|---|---:|---:|---:|---:|"]
    by = defaultdict(list)
    for r in rows:
        by[r.get("run_id")].append(r)
    for run, rs in sorted(by.items(), key=lambda kv: min(x.get("ts", "") for x in kv[1])):
        end = next((r for r in rs if r.get("phase") == "night_end"), None)
        wall = sum((r.get("wall_s") or 0) for r in rs if r.get("phase") == "timed" and r.get("stage") != "T1C") \
            + sum((r.get("duration_s") or 0) for r in rs if r.get("phase") == "wave")
        L.append(f"| {rs[0].get('night')} | {run} | {min(x.get('ts', '') for x in rs)} | {end.get('status') if end else 'no night_end row (cut off)'} | "
                 f"{end.get('cells_done_total') if end else 'n/a'} | {end.get('cells_pending') if end else 'n/a'} | "
                 f"{sum(1 for r in rs if r.get('phase') == 'yield')} | {wall / 60:.1f} |")
    return L + [""]


# ------------------------------------------------------------------------------------------------------------- render
def render(rows, state=None, ref=REF):
    data, cells = valid_rows(rows)
    bat = (rows[0].get("battery") if rows else None) or (state or {}).get("battery_id") or "n/a"
    L = ["# Tier 1 report", "",
         f"Battery: {bat} · nights: {len({r.get('run_id') for r in rows})} · rows: {len(rows)} (valid data rows: {len(data)}) · reference model: {ref}.",
         "Language of the instructions and of the input text: English (all documents are generated English text). Exploratory: six seeds per "
         "comparison; a headline claim needs six more independent seeds, and a comparison still uncertain after twelve is reported as inconclusive.", "",
         "## Accuracy on new texts", ""]
    L += accuracy_section(data, ref)
    xl, inv = crossover_tables(data, ref)
    L += ["## Crossover map by condition", "",
          "Where a condition's winner is not the offloaded MoE, the offload costs something there; where it is, it does not.", ""]
    L += xl or ["No timed cells finished yet.", ""]
    if inv:
        L += ["Winner-is-not-reference counts (cells of the table x 5 metrics): " + ", ".join(f"{s}: {n}" for s, n in sorted(inv.items())), ""]
    L += ["## Statuses", ""] + status_section(cells, state)
    L += ["## Nights and yielding", ""] + nights_section(rows, state)
    unstable = sorted({f"{r.get('stage')}/{r.get('model')}/{r.get('cell')}" for r in rows if r.get("warmup") == "UNSTABLE" and r.get("phase") == "info"})
    L += ["UNSTABLE warm-up (prefill rate did not settle within 5 % in 5 conditioning requests): " + (", ".join(unstable) or "none"), ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+"); ap.add_argument("--out", required=True); ap.add_argument("--state", default=None)
    ap.add_argument("--ref", default=REF)
    a = ap.parse_args(argv)
    state = json.load(open(a.state)) if a.state and os.path.exists(a.state) else None
    rows = load_rows(a.runs)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "TIER1_REPORT.md")
    open(path, "w").write(render(rows, state, a.ref))
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
