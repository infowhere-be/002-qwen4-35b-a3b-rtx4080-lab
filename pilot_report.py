#!/usr/bin/env python3
"""PILOT_REPORT.md from pilot.jsonl: one decision per stage (TRIGGERED / NOT TRIGGERED / INSUFFICIENT DATA) with the numbers.

usage: pilot_report.py <run dir or pilot.jsonl>

Thresholds (agreed table, pilot.json "thresholds" has the same values):
  P1  a resident model has >= 1.15x the aggregate tok/s of Qwen4 at some concurrency in BOTH waves, or R4/R1 <= 0.75 in both waves,
      R_c = throughput(Qwen4, c) / throughput(best resident, c)
  P4  a resident model is >= 1.15x faster than Qwen4 on TTFT or wall time (Qwen4 time / resident time) in BOTH repetitions
  P3  >= 15 % decode tok/s change from cache capacity or from the load mode, same direction in both repetitions
  P5  >= 5 points paired accuracy difference (per document) between Qwen4 and another model, or a model that fails systematically
  P2  >= 10 % reproducible (both seeds, same direction) prefill or decode difference from input or output diversity
"""
import json
import os
import statistics
import sys
from collections import defaultdict

TRIG, NOT, INS = "TRIGGERED", "NOT TRIGGERED", "INSUFFICIENT DATA"
TH = dict(P1_crossover=1.15, P1_r4_r1=0.75, P4_crossover=1.15, P3_change=0.15, P5_points=5.0, P2_change=0.10)


def load_rows(path):
    if os.path.isdir(path):
        path = os.path.join(path, "pilot.jsonl")
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def f(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def ok_rows(rows, stage, phase):
    return [r for r in rows if r.get("stage") == stage and r.get("phase") == phase and r.get("status") == "OK"]


def is_q4(r):
    return r.get("family") == "qwen4"


def decide_P0(rows, th=TH):
    v = [r for r in rows if r.get("stage") == "P0" and r.get("cell") == "verdict"]
    if not v:
        return INS, "no P0 verdict rows", []
    bad = [r["model"] for r in v if r.get("status") != "OK"]
    lines = [f"| {r['model']} | {r.get('status')} | {r.get('evaluated')} / {r.get('expected')} | {r.get('ngl')} | "
             f"{(r.get('placement') or {}).get('offloaded')} | {(r.get('placement') or {}).get('cache_mib')} |" for r in v]
    table = ["| model | verdict | evaluated / expected tokens | -ngl | layers offloaded | cache MiB |", "|---|---|---|---|---|---|"] + lines
    return ("PASS" if not bad else "FAIL"), (f"{len(v)} models checked; failed: {', '.join(bad) or 'none'}"), table


def decide_P1(rows, th=TH):
    w = [r for r in ok_rows(rows, "P1", "wave") if r.get("agg_tps")]
    tp = defaultdict(dict)                                  # (c, wave) -> {model: tps}
    meta = {}
    for r in w:
        tp[(r["concurrency"], r["wave"])][r["model"]] = r["agg_tps"]
        meta[r["model"]] = r
    table = ["| c | wave | Qwen4 tok/s | best resident (tok/s) | resident / Qwen4 | R_c |", "|---|---|---|---|---|---|"]
    ratio, R = {}, {}
    for (c, wave), d in sorted(tp.items()):
        q = next((v for m, v in d.items() if is_q4(meta[m])), None)
        res = {m: v for m, v in d.items() if meta[m].get("resident") and not is_q4(meta[m])}
        if q and res:
            bm = max(res, key=res.get)
            ratio[(c, wave)] = res[bm] / q; R[(c, wave)] = q / res[bm]
            table.append(f"| {c} | {wave} | {f(q)} | {f(res[bm])} ({bm}) | {f(ratio[(c, wave)])} | {f(R[(c, wave)], 3)} |")
    waves = sorted({k[1] for k in tp})
    cs = sorted({k[0] for k in ratio})
    cross = [c for c in cs if all((c, wv) in ratio for wv in waves) and len(waves) >= 2
             and all(ratio[(c, wv)] >= th["P1_crossover"] for wv in waves)]
    r41 = {wv: R[(4, wv)] / R[(1, wv)] for wv in waves if (4, wv) in R and (1, wv) in R}
    r_hit = len(r41) >= 2 and all(v <= th["P1_r4_r1"] for v in r41.values())
    detail = f"crossover (resident >= {th['P1_crossover']}x Qwen4 in both waves) at c={cross or 'none'}; R4/R1 per wave = " \
             + (", ".join(f"wave {k}: {v:.3f}" for k, v in sorted(r41.items())) or "n/a") + f" (trigger <= {th['P1_r4_r1']} in both waves)"
    if not (len(waves) >= 2 and cs) and not r41:
        return INS, "need Qwen4 and a resident model in both waves; " + detail, table
    return (TRIG if cross or r_hit else NOT), detail, table


def decide_P4(rows, th=TH):
    t = ok_rows(rows, "P4", "timed")
    d = defaultdict(dict)                                   # (L, rep) -> model -> (ttft, wall)
    meta = {}
    for r in t:
        d[(r["cell"], r["rep"])][r["model"]] = (r.get("ttft_s"), r.get("wall_s")); meta[r["model"]] = r
    table = ["| prompt | rep | Qwen4 TTFT / wall (s) | best resident TTFT / wall (s) | TTFT x | wall x |", "|---|---|---|---|---|---|"]
    fac = {}                                                # (cell, metric) -> {rep: factor}
    for (cell, rep), m in sorted(d.items()):
        q = next((v for k, v in m.items() if is_q4(meta[k])), None)
        res = [v for k, v in m.items() if meta[k].get("resident") and not is_q4(meta[k])]
        if not q or not res:
            continue
        bt, bw = min(v[0] for v in res if v[0]), min(v[1] for v in res if v[1])
        ft, fw = q[0] / bt, q[1] / bw
        fac.setdefault((cell, "ttft"), {})[rep] = ft; fac.setdefault((cell, "wall"), {})[rep] = fw
        table.append(f"| {cell} | {rep} | {f(q[0], 3)} / {f(q[1], 3)} | {f(bt, 3)} / {f(bw, 3)} | {f(ft)} | {f(fw)} |")
    hits = [k for k, v in fac.items() if len(v) >= 2 and all(x >= th["P4_crossover"] for x in v.values())]
    if not any(len(v) >= 2 for v in fac.values()):
        return INS, "need Qwen4 and a resident model in both repetitions", table
    return (TRIG if hits else NOT), f"resident >= {th['P4_crossover']}x faster than Qwen4 in both reps: {hits or 'none'}", table


def rel(a, b):
    return None if a is None or not b else (a - b) / b


def decide_P3(rows, th=TH):
    t = [r for r in ok_rows(rows, "P3", "timed") if r.get("decode_tps")]
    by = {(r["cache_label"], r["load_mode"], r["workload"], r["rep"]): r for r in t}
    table = ["| factor | fixed | rep | change | PCIe rx MB/s (a / b) |", "|---|---|---|---|---|"]
    eff = defaultdict(dict)
    labels = sorted({k[0] for k in by}); modes = sorted({k[1] for k in by}); wls = sorted({k[2] for k in by}); reps = sorted({k[3] for k in by})
    if "fit" in labels and "half" in labels:
        for mode in modes:
            for wl in wls:
                for rp in reps:
                    a, b = by.get(("fit", mode, wl, rp)), by.get(("half", mode, wl, rp))
                    if a and b:
                        ch = rel(a["decode_tps"], b["decode_tps"]); eff[("capacity fit vs half", f"{mode}/{wl}")][rp] = ch
                        table.append(f"| capacity fit vs half | {mode}/{wl} | {rp} | {ch:+.1%} | {f(a.get('pcie_rx_mean_mbs'), 0)} / {f(b.get('pcie_rx_mean_mbs'), 0)} |")
    if len(modes) >= 2:
        m0, m1 = modes[0], modes[1]
        for lab in labels:
            for wl in wls:
                for rp in reps:
                    a, b = by.get((lab, m0, wl, rp)), by.get((lab, m1, wl, rp))
                    if a and b:
                        ch = rel(a["decode_tps"], b["decode_tps"]); eff[(f"load mode {m0} vs {m1}", f"{lab}/{wl}")][rp] = ch
                        table.append(f"| load mode {m0} vs {m1} | {lab}/{wl} | {rp} | {ch:+.1%} | {f(a.get('pcie_rx_mean_mbs'), 0)} / {f(b.get('pcie_rx_mean_mbs'), 0)} |")
    paired = {k: v for k, v in eff.items() if len(v) >= 2}
    if not paired:
        return INS, "need both repetitions of at least one paired variant", table
    hits = [k for k, v in paired.items() if all(abs(x) >= th["P3_change"] for x in v.values())
            and (all(x > 0 for x in v.values()) or all(x < 0 for x in v.values()))]
    return (TRIG if hits else NOT), f"decode change >= {th['P3_change']:.0%} in both reps, same direction: {hits or 'none'}", table


def decide_P5(rows, th=TH):
    s = [r for r in rows if r.get("stage") == "P5" and r.get("phase") == "score"]
    q = {r["doc_id"]: r for r in s if is_q4(r) and r.get("frac") is not None}
    models = sorted({r["model"] for r in s if not is_q4(r)})
    table = ["| model | docs paired | mean accuracy | Qwen4 on same docs | paired diff (points) | failures |", "|---|---|---|---|---|---|"]
    hits, any_pair = [], False
    for m in models:
        mine = {r["doc_id"]: r for r in s if r["model"] == m}
        fails = sum(1 for r in mine.values() if r.get("status") in ("INVALID_FORMAT", "TRUNCATED", "ERROR", "TIMEOUT"))
        pair = [d for d in mine if d in q and mine[d].get("frac") is not None]
        if pair:
            any_pair = True
            diff = 100 * statistics.mean(q[d]["frac"] - mine[d]["frac"] for d in pair) if len(pair) else None
            table.append(f"| {m} | {len(pair)} | {100 * statistics.mean(mine[d]['frac'] for d in pair):.1f} % | "
                         f"{100 * statistics.mean(q[d]['frac'] for d in pair):.1f} % | {diff:+.1f} | {fails}/{len(mine)} |")
            if abs(diff) >= th["P5_points"]:
                hits.append(f"{m} ({diff:+.1f} pts)")
        if mine and fails / len(mine) >= 0.5:
            hits.append(f"{m} fails systematically ({fails}/{len(mine)})")
    qf = [r for r in q.values()]
    if not any_pair and not hits:
        return INS, "no document scored for Qwen4 and another model", table
    return (TRIG if hits else NOT), f"|paired difference| >= {th['P5_points']} points or systematic failure: {hits or 'none'}", table


def decide_P2(rows, th=TH):
    t = [r for r in ok_rows(rows, "P2", "timed") if r.get("decode_tps")]
    models = sorted({r["model"] for r in t})
    table = ["| model | factor | metric | seed 1 | seed 2 |", "|---|---|---|---|---|"]
    hits, evaluable = [], False
    for m in models:
        rm = [r for r in t if r["model"] == m]
        seeds = sorted({r["seed"] for r in rm})
        tests = [("input A vs D", "input_pattern", "homogeneous", "diverse", "prefill_tps"),
                 ("input A vs D", "input_pattern", "homogeneous", "diverse", "decode_tps"),
                 ("output one vs alternating", "output_pattern", "one-topic", "alternating", "decode_tps")]
        for name, key, a, b, metric in tests:
            ch = {}
            for sd in seeds:
                va = [r[metric] for r in rm if r["seed"] == sd and r[key] == a and r.get(metric)]
                vb = [r[metric] for r in rm if r["seed"] == sd and r[key] == b and r.get(metric)]
                if va and vb:
                    ch[sd] = rel(statistics.mean(va), statistics.mean(vb))
            if len(ch) >= 2:
                evaluable = True
                table.append(f"| {m} | {name} | {metric} | " + " | ".join(f"{v:+.1%}" for _, v in sorted(ch.items())[:2]) + " |")
                if all(abs(x) >= th["P2_change"] for x in ch.values()) and (all(x > 0 for x in ch.values()) or all(x < 0 for x in ch.values())):
                    hits.append(f"{m}: {name} {metric}")
    if not evaluable:
        return INS, "need both seeds of at least one 2x2 comparison", table
    return (TRIG if hits else NOT), f"difference >= {th['P2_change']:.0%} in both seeds, same direction: {hits or 'none'}", table


DECIDERS = [("P0", "P0 smoke test and placement audit", decide_P0), ("P1", "P1 concurrency 1/2/4", decide_P1),
            ("P4", "P4 short requests", decide_P4), ("P3", "P3 cache capacity and load mode (Qwen4)", decide_P3),
            ("P5", "P5 accuracy on new texts", decide_P5), ("P2", "P2 input/output diversity", decide_P2)]


def decide(rows, th=TH):
    return {s: fn(rows, th) for s, _, fn in DECIDERS}


def coverage(rows):
    out = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r.get("phase") in ("timed", "wave", "cold", "score") and r.get("stage"):
            out[r["stage"]][r.get("status")] += 1
    return out


def render(rows, th=TH):
    dec = decide(rows, th)
    L = ["# Pilot report", "", f"Run: {rows[0].get('run_id') if rows else 'n/a'} · rows: {len(rows)} · "
         "decisions use the thresholds of the agreed table; a performance trigger counts only when it shows in both independent blocks.", ""]
    L += ["## Decisions", "", "| stage | decision | why |", "|---|---|---|"]
    names = {s: n for s, n, _ in DECIDERS}
    for s, _, _ in DECIDERS:
        d, why, _t = dec[s]
        L.append(f"| {names[s]} | **{d}** | {why} |")
    L += ["", "(P0 is a gate: PASS or FAIL. Its token accounting must be correct before the other stages mean anything.)", ""]
    for s, n, _ in DECIDERS:
        d, why, table = dec[s]
        L += [f"## {n}: {d}", "", why, ""] + (table + [""] if table else [])
    L += ["## Coverage", "", "| stage | status counts |", "|---|---|"]
    for s, c in sorted(coverage(rows).items()):
        L.append(f"| {s} | " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))) + " |")
    nr = defaultdict(set)
    for r in rows:
        if r.get("status") == "NOT_RUN":
            nr[r.get("reason")].add(f"{r.get('stage')}/{r.get('model')}")
    if nr:
        L += ["", "NOT_RUN reasons: " + "; ".join(f"{k}: {len(v)} model-stage groups" for k, v in sorted(nr.items(), key=lambda kv: str(kv[0])))]
    unstable = sorted({f"{r.get('stage')}/{r.get('model')}/{r.get('cell')}" for r in rows if r.get("warmup") == "UNSTABLE" and r.get("phase") == "info"})
    L += ["", "UNSTABLE warm-up (prefill rate did not settle within 5 % in 5 conditioning requests): " + (", ".join(unstable) or "none")]
    L += ["", "## Energy (GPU-only, nvidia-smi power.draw integrated over the request window)", "",
          "| stage | model | median J per 1,000 generated tokens | requests |", "|---|---|---|---|"]
    ej = defaultdict(list)
    for r in rows:
        if r.get("j_per_1k_tokens") is not None and r.get("phase") in ("timed", "wave"):
            ej[(r["stage"], r["model"])].append(r["j_per_1k_tokens"])
    for (s, m), v in sorted(ej.items()):
        L.append(f"| {s} | {m} | {med(v):.0f} | {len(v)} |")
    jc = defaultdict(list)
    for r in rows:
        if r.get("j_per_correct") is not None:
            jc[r["model"]].append(r["j_per_correct"])
    if jc:
        L += ["", "Joules per correct answer (P5): " + ", ".join(f"{m} {med(v):.0f}" for m, v in sorted(jc.items()))]
    L.append("")
    return "\n".join(L)


def main(argv):
    if len(argv) < 2:
        print(__doc__); return 2
    path = argv[1]
    rows = load_rows(path)
    out = os.path.join(path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path)), "PILOT_REPORT.md")
    open(out, "w").write(render(rows))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
