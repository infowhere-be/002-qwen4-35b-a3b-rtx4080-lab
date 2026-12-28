#!/usr/bin/env python3
"""Tier 1 plan and GPU-time estimate (pure functions, stdlib only, no GPU, no network).

The plan is the list of every measured cell of the battery, grouped so that one llama-server load serves many cells and
ordered in BLOCKS: a block is a comparable unit that a night should finish whole (accuracy: a block of seeds across all
models; the other stages: one model's share of the stage). The order inside a block is shuffled with a recorded seed,
so no model or condition always runs first in a night.

Cell id formats (stable across nights, the key of the resume state):
  T1A|<model>|<doc_id>                       accuracy on a generated document (scenario, size and seed are in the doc id)
  T1B|<model>|in<tokens>|out<tokens>|r<rep>  short request
  T1C|<model>|c<n>|<mix>|w<wave>             concurrent wave
  T1D|<model>|cap<label>|<mode>|<work>|r<rep>   MoE cache capacity and load mode
  T1E|<model>|<work>|r<rep>                  same-model MoE ablation (resident vs forced expert offload)

usage:  tier1_plan.py estimate --config tier1.json [--corpus corpus/out] [--stages "T1A T1B"] [--done state.json]
"""
import argparse
import json
import math
import os
import random
import re
import sys

STAGE_ORDER = ["T1B", "T1C", "T1E", "T1D", "T1A"]       # cheap, high-signal stages first; accuracy blocks fill the later nights
DOC_RE = re.compile(r"^([A-E])-(\d+k)-s(\d+)(?:-[a-z]+)?\.json$")
SIZE_ORDER = ["8k", "16k", "32k"]


# ------------------------------------------------------------------------------------------------------------ helpers
def ctx_for(prompt_tokens, out_tokens, margin=512, step=2048, cap=None):
    """Allocated context for a server: prompt + output + margin, rounded up to a multiple of `step`; never above `cap`
    (the model's trained maximum, when known)."""
    c = int(math.ceil((prompt_tokens + out_tokens + margin) / step) * step)
    return min(c, cap) if cap else c


def docs_from_dir(path):
    """[{doc_id, scenario, size_target, seed}] from the file names of corpus/out (no JSON is read)."""
    out = []
    for f in sorted(os.listdir(path)):
        m = DOC_RE.match(f)
        if m:
            out.append(dict(doc_id=f[:-5], scenario=m.group(1), size_target=m.group(2), seed=int(m.group(3))))
    return out


def model_out_budget(cfg, model):
    st = cfg["stages"]["T1A"]
    return next((m.get("acc_n_predict") for m in cfg["models"] if m["name"] == model and m.get("acc_n_predict")), st["n_predict"])


def cell(stage, model, cid, name, rep, **params):
    return dict(id=cid, stage=stage, model=model, name=name, rep=rep, params=params)


# ----------------------------------------------------------------------------------------------------------- the plan
def build_plan(cfg, docs, order_seed, waves=None, stages=None):
    """-> list of blocks. block = {id, stage, label, groups: [{gid, model, kind, params, cells: [...]}]}.
    `docs` are the available documents (doc_id, scenario, size_target, seed); a missing document still gets its cell (it will be
    recorded NO_CORPUS_DOC) so a gap in the corpus is visible, never silently dropped."""
    stages = stages or [s for s in STAGE_ORDER if s in cfg["stages"]]
    rng = random.Random(order_seed)
    plan = []
    for s in stages:
        fn = globals()["_plan_" + s]
        blocks = fn(cfg, docs, random.Random(f"{order_seed}/{s}"), waves)
        random.Random(f"{order_seed}/{s}/blocks").shuffle(blocks)
        plan.extend(blocks)
    del rng
    return plan


def _plan_T1A(cfg, docs, rng, waves):
    sc = cfg["stages"]["T1A"]
    have = {(d["scenario"], d["size_target"], d["seed"]): d["doc_id"] for d in docs}
    blocks = []
    for bi, seeds in enumerate(sc["seed_blocks"]):
        models = list(sc["models"]); rng.shuffle(models)
        groups = []
        for m in models:
            out = model_out_budget(cfg, m)
            sizes = list(sc["sizes"]); rng.shuffle(sizes)
            for size in sizes:
                cells = []
                combos = [(s, sd) for s in sc["scenarios"] for sd in seeds]
                rng.shuffle(combos)
                for scen, seed in combos:
                    did = have.get((scen, size, seed)) or f"{scen}-{size}-s{seed}"
                    cells.append(cell("T1A", m, f"T1A|{m}|{did}", did, seed, doc_id=did, scenario=scen, size=size, seed=seed,
                                      available=(scen, size, seed) in have, n_predict=out))
                groups.append(dict(gid=f"T1A|{m}|{size}|b{bi}", model=m, kind="accuracy",
                                   params=dict(size=size, n_predict=out, doc_tokens=sc["doc_tokens"][size], margin=sc.get("ctx_margin", 512)),
                                   cells=cells))
        blocks.append(dict(id=f"T1A|seeds-{seeds[0]}-{seeds[-1]}", stage="T1A", label=f"accuracy, seeds {seeds}", groups=groups))
    return blocks


def _plan_T1B(cfg, docs, rng, waves):
    sc = cfg["stages"]["T1B"]
    blocks = []
    for m in sc["models"]:
        cells = []
        for L in sc["input_tokens"]:
            for O in sc["output_tokens"]:
                for r in range(1, sc["reps"] + 1):
                    cells.append(cell("T1B", m, f"T1B|{m}|in{L}|out{O}|r{r}", f"in={L}/out={O}", r, input_tokens=L, output_tokens=O))
        rng.shuffle(cells)
        groups = [dict(gid=f"T1B|{m}", model=m, kind="short", params=dict(ctx_total=sc["ctx_total"]), cells=cells)]
        blocks.append(dict(id=f"T1B|{m}", stage="T1B", label=f"short requests, {m}", groups=groups))
    return blocks


def choose_waves(cfg, docs=(), order_seed=0):
    """5 waves, or the fallback (3) when the estimate of the whole concurrency stage exceeds its budget."""
    sc = cfg["stages"]["T1C"]
    full = sc["waves"]
    est = estimate(cfg, build_plan(cfg, docs, order_seed, waves=full, stages=["T1C"]))["stages"].get("T1C", {})
    return full if est.get("gpu_min", 0) <= sc.get("budget_min", 240) else sc.get("waves_fallback", 3)


def _plan_T1C(cfg, docs, rng, waves):
    sc = cfg["stages"]["T1C"]
    waves = waves or sc["waves"]
    blocks = []
    for m in sc["models"]:
        groups = []
        cs = list(sc["concurrency"]); rng.shuffle(cs)
        for c in cs:
            cells = []
            for mix in sc["mixes"]:
                for w in range(1, waves + 1):
                    cells.append(cell("T1C", m, f"T1C|{m}|c{c}|{mix}|w{w}", f"c={c}/mix={mix}/wave={w}", w, concurrency=c, mix=mix, wave=w))
            rng.shuffle(cells)
            groups.append(dict(gid=f"T1C|{m}|c{c}", model=m, kind="concurrency",
                               params=dict(np=c, ctx_total=c * sc["ctx_per_slot"]), cells=cells))
        blocks.append(dict(id=f"T1C|{m}", stage="T1C", label=f"concurrency, {m}", groups=groups))
    return blocks


def _plan_T1D(cfg, docs, rng, waves):
    sc = cfg["stages"]["T1D"]
    blocks = []
    for m in sc["models"]:
        groups = []
        variants = [(lab, mode) for lab in sc["cache_fractions"] for mode in sc["load_modes"]]
        rng.shuffle(variants)
        for lab, mode in variants:
            cells = [cell("T1D", m, f"T1D|{m}|cap{lab}|{mode}|{wl}|r{r}", f"cap={lab}/mode={mode}/work={wl}", r, cache_label=lab,
                          load_mode=mode, workload=wl)
                     for wl in sc["workloads"] for r in range(1, sc["reps"] + 1)]
            rng.shuffle(cells)
            groups.append(dict(gid=f"T1D|{m}|{lab}|{mode}", model=m, kind="cache",
                               params=dict(ctx_total=sc["ctx_total"], cache_label=lab, cache_fraction=sc["cache_fractions"][lab],
                                           load_mode=mode, fit_model=m), cells=cells))
        blocks.append(dict(id=f"T1D|{m}", stage="T1D", label=f"cache capacity and load mode, {m}", groups=groups))
    return blocks


def _plan_T1E(cfg, docs, rng, waves):
    sc = cfg["stages"]["T1E"]
    models = list(sc["models"]); rng.shuffle(models)
    groups = []
    for m in models:
        cells = [cell("T1E", m, f"T1E|{m}|{wl}|r{r}", f"work={wl}", r, workload=wl) for wl in sc["workloads"] for r in range(1, sc["reps"] + 1)]
        rng.shuffle(cells)
        groups.append(dict(gid=f"T1E|{m}", model=m, kind="ablation", params=dict(ctx_total=sc["ctx_total"]), cells=cells))
    return [dict(id="T1E|ablation", stage="T1E", label="same-model MoE ablation", groups=groups)]


def all_cells(plan):
    for b in plan:
        for g in b["groups"]:
            for c in g["cells"]:
                yield b, g, c


# ---------------------------------------------------------------------------------------------------- GPU-time estimate
LONG_FACTOR = {128: 1.0, 512: 1.0, 2048: 1.0, 8192: 1.0, 9300: 1.0, 18500: 1.25, 37000: 1.8}   # prefill slows with length (attention)


def prefill_s(perf, tokens):
    f = 1.0 if tokens <= 12000 else (1.25 if tokens <= 24000 else 1.8)
    return perf.get("floor_s", 0.1) + f * tokens / perf["prefill_tps"]


def request_s(perf, in_tokens, out_tokens, overhead=1.5):
    """Wall time of one timed request: first-token floor + prefill + decode + client overhead (template, tokenize, telemetry tail)."""
    return prefill_s(perf, in_tokens) + out_tokens / perf["decode_tps"] + overhead


def wave_s(perf, c):
    w = perf["wave_s"]
    if str(c) in w:
        return w[str(c)]
    k = max(int(x) for x in w)                  # extrapolate beyond the measured levels: time grows ~1.7x per doubling
    return w[str(k)] * (1.7 ** math.log2(c / k))


def prelude_s(perf, in_tokens, n=3.5):
    """1 cold + about 2.5 conditioning requests (prefill-only) at the measured length."""
    return n * (prefill_s(perf, in_tokens) + 1.5)


def group_seconds(cfg, g, seen_ngl):
    perf = cfg["perf"][g["model"]]
    m = next(x for x in cfg["models"] if x["name"] == g["model"])
    p, kind = g["params"], g["kind"]
    t = perf["load_s"] + 6                                  # container start, health wait, docker rm
    ctx = p.get("ctx_total") or ctx_for(p.get("doc_tokens", 0), p.get("n_predict", 0), p.get("margin", 512))
    if m.get("ngl_search") and (g["model"], ctx) not in seen_ngl:
        seen_ngl.add((g["model"], ctx)); t += perf.get("ngl_search_s", 120)
    if kind == "cache" and (p["fit_model"], "fit") not in seen_ngl:
        seen_ngl.add((p["fit_model"], "fit")); t += perf["load_s"] + 8          # one extra load to read the fitted cache size
    shapes = set()
    for c in g["cells"]:
        cp = c["params"]
        if kind == "accuracy":
            t += request_s(perf, p["doc_tokens"], perf.get("acc_out", 300))
        elif kind == "short":
            L = cp["input_tokens"]
            if L not in shapes:
                shapes.add(L); t += prelude_s(perf, L)
            t += request_s(perf, L, cp["output_tokens"])
        elif kind == "concurrency":
            if "x" not in shapes:
                shapes.add("x"); t += prelude_s(perf, cfg["stages"]["T1C"]["input_tokens"])
            t += wave_s(perf, cp["concurrency"]) + 4
        elif kind in ("cache", "ablation"):
            st = cfg["stages"][c["stage"]]
            if "x" not in shapes:
                shapes.add("x"); t += prelude_s(perf, st["input_tokens"])
            t += request_s(perf, st["input_tokens"], st["output_tokens"])
    return t


def estimate(cfg, plan, done=None):
    """GPU minutes per stage and block for the cells not in `done`, and the number of nights (first-fit packing of whole blocks)."""
    done = set(done or [])
    seen, stages, blocks = set(), {}, []
    for b in plan:
        sec, reqs, cells = 0.0, 0, 0
        for g in b["groups"]:
            gg = dict(g, cells=[c for c in g["cells"] if c["id"] not in done])
            if not gg["cells"]:
                continue
            sec += group_seconds(cfg, gg, seen)
            cells += len(gg["cells"])
            reqs += len(gg["cells"]) * (g["params"].get("np", 1) if g["kind"] == "concurrency" else 1)
        blocks.append(dict(id=b["id"], stage=b["stage"], gpu_min=round(sec / 60, 1), cells=cells, requests=reqs))
        s = stages.setdefault(b["stage"], dict(gpu_min=0.0, cells=0, requests=0, blocks=0))
        s["gpu_min"] = round(s["gpu_min"] + sec / 60, 1); s["cells"] += cells; s["requests"] += reqs; s["blocks"] += 1
    night = cfg.get("night", {})
    window, cont = night.get("window_min", 270), night.get("contingency", 1.15)
    total = round(sum(s["gpu_min"] for s in stages.values()), 1)
    return dict(stages=stages, blocks=blocks, total_min=total, total_h=round(total / 60, 1), window_min=window, contingency=cont,
                nights=pack_nights([b["gpu_min"] * cont for b in blocks if b["cells"]], window))


def pack_nights(block_minutes, window):
    """Nights needed when each night starts the first block that still fits whole, and a block larger than a night spans nights.
    Mirrors the runner's rule (Tier1.pick_block)."""
    pending = list(block_minutes)
    nights = 0
    while pending:
        nights += 1
        left = window
        progressed = True
        while progressed and pending:
            progressed = False
            for i, m in enumerate(pending):
                if m <= left:
                    left -= m; pending.pop(i); progressed = True; break
            else:
                big = next((i for i, m in enumerate(pending) if m > window), None)
                if big is not None and left >= 30:
                    pending[big] -= left; left = 0           # runs until the deadline, resumes next night
                    if pending[big] <= 0:
                        pending.pop(big)
                    progressed = False
        if nights > 200:
            break
    return nights


def render_estimate(est, cfg):
    names = {"T1A": "accuracy (6 seeds)", "T1B": "short requests", "T1C": "concurrency", "T1D": "cache capacity and load mode",
             "T1E": "same-model MoE ablation"}
    L = ["| stage | what | cells | requests | est. GPU minutes | est. GPU hours |", "|---|---|---:|---:|---:|---:|"]
    for s in STAGE_ORDER:
        if s in est["stages"]:
            e = est["stages"][s]
            L.append(f"| {s} | {names[s]} | {e['cells']} | {e['requests']} | {e['gpu_min']:.0f} | {e['gpu_min'] / 60:.1f} |")
    L.append(f"| total | | {sum(e['cells'] for e in est['stages'].values())} | {sum(e['requests'] for e in est['stages'].values())} | "
             f"{est['total_min']:.0f} | {est['total_h']} |")
    L.append("")
    L.append(f"Night windows of {est['window_min']} min (4.5 h) with a x{est['contingency']} allowance for yielding and reloads: "
             f"**{est['nights']} nights** (whole blocks first-fit; a block longer than a night spans nights).")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate")
    e.add_argument("--config", required=True); e.add_argument("--corpus", default=None)
    e.add_argument("--stages", default=""); e.add_argument("--done", default=None); e.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    docs = docs_from_dir(a.corpus) if a.corpus and os.path.isdir(a.corpus) else []
    stages = [s for s in a.stages.replace(",", " ").split() if s in cfg["stages"]] or None
    seed = cfg.get("order_seed", 20261229)
    waves = choose_waves(cfg, docs, seed) if (not stages or "T1C" in stages) else None
    plan = build_plan(cfg, docs, seed, waves, stages)
    done = []
    if a.done and os.path.exists(a.done):
        try:
            done = list(json.load(open(a.done)).get("done", {}))
        except (ValueError, AttributeError):
            done = []
    est = estimate(cfg, plan, done)
    if a.json:
        print(json.dumps(est, indent=1)); return 0
    print(render_estimate(est, cfg))
    if waves:
        print(f"Concurrency waves per cell: {waves}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
