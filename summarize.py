#!/usr/bin/env python3
"""Reads one lab run directory (copied from the server) and writes SUMMARY.md: speed, memory per scenario,
placement proof and the deterministic part of the long-context score. Usage: summarize.py <run_dir>"""
import csv, json, os, re, statistics as st, sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "remote"))
import needles_hard as nh  # noqa: E402  strict scorer (v2) and the original one (v1)
from status import derive_status, ps_context  # noqa: E402

R = sys.argv[1]
P = lambda *a: os.path.join(R, *a)


def jl(name):
    return [json.loads(l) for l in open(P(name))] if os.path.exists(P(name)) else []


def ts(s):
    for f in ("%Y/%m/%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s.strip(), f)
        except ValueError:
            pass


# ---- windows per scenario ----
win = {}
if os.path.exists(P("windows.csv")):
    for lab, ctx, kind, t in csv.reader(open(P("windows.csv"))):
        win.setdefault((lab, ctx), {})[kind] = ts(t)
gpu = []
if os.path.exists(P("gpu.csv")):
    for row in list(csv.reader(open(P("gpu.csv"))))[1:]:
        try:
            gpu.append((ts(row[0]), int(row[1].split()[0])))
        except (ValueError, IndexError):
            pass
mem = []
if os.path.exists(P("container-mem.txt")):
    for line in open(P("container-mem.txt")):
        m = re.match(r"(\S+ \S+) ([\d.]+)([GM]i?B)", line)
        if m:
            mem.append((ts(m[1]), float(m[2]) * (1024 if m[3].startswith("G") else 1)))
vm = []
if os.path.exists(P("vmstat.txt")):
    for line in open(P("vmstat.txt")):
        f = line.split()
        if len(f) >= 19 and f[0].isdigit():
            vm.append((ts(f[-2] + " " + f[-1]), int(f[6]), int(f[7]), int(f[8])))  # si so bi(KB/s)


def inwin(series, w):
    return [x for x in series if x[0] and w.get("start") and w.get("end") and w["start"] <= x[0] <= w["end"]]


def mx(v):
    return max(v) if v else None


out = ["# Qwen4-35B-A3B lab summary", f"Run: `{os.path.basename(R)}`", ""]
if os.path.exists(P("versions.txt")):
    out += ["```", open(P("versions.txt")).read().strip(), "```", ""]
if os.path.exists(P("ABORT")):
    out += ["**Watchdog ABORT:** " + open(P("ABORT")).read().strip(), ""]

# ---- speed table ----
def e2e(xs):
    v = [x["gen_tokens"] / x["wall_s"] for x in xs if x.get("gen_tokens") and x.get("wall_s")]
    return round(st.median(v), 1) if v else "-"


load = {(r[0], r[1]): r[2] for r in csv.reader(open(P("load-times.csv")))} if os.path.exists(P("load-times.csv")) else {}
vload = {(r[0], r[1]): r[2] for r in csv.reader(open(P("vram-after-load.csv")))} if os.path.exists(P("vram-after-load.csv")) else {}
sp = jl("speed.jsonl")
groups = {}
for r in sp:
    groups.setdefault((r["label"], str(r["ctx"])), []).append(r)
out += ["## Speed (measured)", "",
        "Ollama warm prefill/TTFT are not a measurement (the prompt prefix is reused); see the new-prompt table below.", "",
        "| Config | Ctx | Prompt tok | Load s | VRAM after load MiB | VRAM peak MiB | Container RAM peak MiB | Swap in/out KB/s max | Disk read MB/s max | Prefill tok/s cold/warm | Decode tok/s cold/warm | TTFT s cold/warm | Total s warm | End-to-end tok/s warm |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for (lab, ctx), rs in sorted(groups.items()):
    cold = [r for r in rs if r["run"] == 1]; warm = [r for r in rs if r["run"] > 1]
    med = lambda k, xs: round(st.median([x[k] for x in xs if x.get(k) is not None]), 1) if [x for x in xs if x.get(k) is not None] else "-"
    w = win.get((lab, ctx)) or win.get((lab, "all"), {})
    g = [v for _, v in inwin(gpu, w)]; m = [v for _, v in inwin(mem, w)]; v = inwin(vm, w)
    out.append(f"| {lab} | {ctx} | {med('prompt_tokens', rs)} | {load.get((lab, ctx), '-')} | {vload.get((lab, ctx), '-')} | {mx(g) or '-'} | "
               f"{round(mx(m)) if m else '-'} | {mx([x[1] for x in v]) or 0}/{mx([x[2] for x in v]) or 0} | {round((mx([x[3] for x in v]) or 0)/1024)} | "
               f"{med('prefill_tps', cold)}/{med('prefill_tps', warm)} | {med('decode_tps', cold)}/{med('decode_tps', warm)} | "
               f"{med('ttft_s', cold)}/{med('ttft_s', warm)} | {med('wall_s', warm)} | {e2e(warm)} |")
out.append("")

# ---- benchmark: accuracy x speed (hidden facts) ----
hard = [r for r in sp if r.get("mode") == "bench" and r.get("suite") == "hard"]
if hard:
    exp_ctx = {}
    for r in hard:
        if r.get("backend") == "llama" and r.get("prompt_tokens"):
            exp_ctx.setdefault(r["ctx"], []).append(r["prompt_tokens"])
    exp_ctx = {c: st.median(v) for c, v in exp_ctx.items()}
    for r in hard:   # every number is recomputed from the stored answer; v1 and v2 are both shown
        if r.get("content") is not None:
            r["v2"] = nh.score(r["content"]); r["v1"] = r.get("score_v1") or nh.score_v1(r["content"])
            if not r.get("status"): r["score"] = r["v2"]   # old rows: status from the strict scorer, not the original one
        r["st"] = derive_status(r, exp_ctx.get(r["ctx"]), ps_context(R, r["model"], r["ctx"]) if r.get("backend") == "ollama" else None)
    out += ["## Hard quality: 24 questions (automatic scoring)", "",
            "Scorer v2 (strict) is the main score; v1 (the original permissive scorer) is shown for comparison. "
            "A cell whose request was truncated or impossible shows its status instead of a score.", "",
            "D distractor /6 · U update /4 · H 3 hops /4 · C counting and order /4 · A no answer, do not invent /6", "",
            "| Model | Ctx | Prompt tok (evaluated) | Status | v2 /24 (median) | v1 /24 (median) | D | U | H | C | A | Schema ok | Generation tok/s | Total s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    gh = {}
    for r in hard:
        gh.setdefault((r["label"], str(r["ctx"])), []).append(r)
    for (lab, ctx), rs in sorted(gh.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        med = lambda xs: round(st.median(xs), 1)
        good = [x for x in rs if x["st"] in ("OK", "INVALID_FORMAT") and "v2" in x]   # an invalid-format answer still counts, as wrong
        bad = [x["st"] for x in rs if x["st"] != "OK"]
        status = "OK" if not bad else ", ".join(sorted(set(bad))) + f" ({len(bad)}/{len(rs)})"
        dec = [x["decode_tps"] for x in rs if x.get("decode_tps")]
        if good:
            cat = lambda c: med([int(x["v2"]["by_cat"].get(c, "0/0").split("/")[0]) for x in good])
            cells = [med([x["v2"]["correct"] for x in good]), med([x["v1"]["correct"] for x in good]),
                     cat("D"), cat("U"), cat("H"), cat("C"), cat("A"), f"{sum(x['v2']['schema_ok'] for x in good)}/{len(good)}"]
        else:
            cells = ["-"] * 8
        out.append(f"| {lab} | {ctx} | {rs[0].get('prompt_tokens') or '-'} | {status} | " + " | ".join(str(c) for c in cells) +
                   f" | {med(dec) if dec else '-'} | {med([x['wall_s'] for x in rs if x.get('wall_s')]) if any(x.get('wall_s') for x in rs) else '-'} |")
    out.append("")

if hard:
    # Time of a NEW prompt with the weights already loaded = prefill + decode from the runtime's own timings.
    # llama.cpp: warm repeats (cache_prompt=false, nothing is reused). Ollama: only the first (cold) attempt, because warm
    # repeats reuse the prompt prefix (prefill ~0.03 s) and the cold wall time includes loading the model. n = attempts used.
    out += ["## Time for a new prompt, weights loaded (prefill + decode from runtime timings)", "",
            "| Model | Ctx | Status | n | Prefill s | Decode s | Total s |", "|---|---|---|---|---|---|---|"]
    for (lab, ctx), rs in sorted(gh.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        use = [x for x in rs if (x["cold"] if x.get("backend") == "ollama" else not x["cold"])
               and x.get("prefill_tps") and x.get("decode_tps") and x.get("prompt_tokens") and x.get("gen_tokens")]
        stt = "OK" if all(x["st"] == "OK" for x in use) else "/".join(sorted({x["st"] for x in use if x["st"] != "OK"}))
        if not use:
            out.append(f"| {lab} | {ctx} | {'/'.join(sorted({x['st'] for x in rs}))} | 0 | - | - | - |"); continue
        pre = st.median(x["prompt_tokens"] / x["prefill_tps"] for x in use); dec = st.median(x["gen_tokens"] / x["decode_tps"] for x in use)
        out.append(f"| {lab} | {ctx} | {stt} | {len(use)} | {pre:.1f} | {dec:.1f} | {pre + dec:.1f} |")
    out.append("")

bench = [r for r in sp if r.get("mode") == "bench" and r.get("suite", "easy") == "easy"]
if bench:
    fits = {}
    for f in os.listdir(R):
        if f.startswith("ollama-ps-") and f.endswith(".json"):
            try:
                for m in json.load(open(P(f))).get("models", []):
                    fits[m["name"]] = f"{round(m.get('size_vram', 0) / max(m.get('size', 1), 1) * 100)} % on GPU"
            except Exception:
                pass
    out += ["## Benchmark: accuracy x speed (facts hidden in the book; automatic scoring)", "",
            "| Model | Ctx | Prompt tok | Correct median /10 | Simple /8 | Linking facts /2 | Read tok/s | Generation tok/s | First word s | Total s | Fits on GPU? |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    g2 = {}
    for r in bench:
        g2.setdefault((r["label"], str(r["ctx"])), []).append(r)
    for (lab, ctx), rs in sorted(g2.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        m = lambda k: round(st.median([x[k] for x in rs if x.get(k) is not None]), 1) if [x for x in rs if x.get(k) is not None] else "-"
        acc = st.median([x["score"]["correct"] for x in rs])
        sg = st.median([int(x["score"]["single"].split("/")[0]) for x in rs]); mh = st.median([int(x["score"]["multihop"].split("/")[0]) for x in rs])
        trunc = " (TRUNCATED?)" if rs[0].get("prompt_tokens") and int(ctx) > 8192 and rs[0]["prompt_tokens"] < int(ctx) * 0.6 else ""
        fit = fits.get(lab, "partial: experts in RAM" if not rs[0].get("backend") == "ollama" else "-")
        # Ollama reuses the KV of an identical prompt between runs (no cache_prompt=false): warm prefill/TTFT are not
        # a measurement there, so for Ollama rows prefill and TTFT come from the cold run only (marked "cold").
        if rs[0].get("backend") == "ollama":
            cold = [x for x in rs if x.get("run") == 1] or rs[:1]
            mc = lambda k: round(cold[0][k], 1) if cold and cold[0].get(k) is not None else "-"
            pre, tt = f"{mc('prefill_tps')} (cold)", f"{mc('ttft_s')} (cold)"
        else:
            pre, tt = m('prefill_tps'), m('ttft_s')
        out.append(f"| {lab} | {ctx} | {m('prompt_tokens')}{trunc} | {acc} | {sg} | {mh} | {pre} | {m('decode_tps')} | {tt} | {m('wall_s')} | {fit} |")
    out.append("")

# ---- placement proof ----
out += ["## Where each part of the model sits (measured proof)", ""]
for f in sorted(os.listdir(R)):
    if f.endswith(".txt") and f.startswith(("placement-proof-", "prova-")) and "-cpu-" not in f:   # "prova-" = name used by earlier runs
        out += ["```", open(P(f)).read().strip(), "```"]
    if f.startswith("placement-") and not f.startswith("placement-proof-"):
        lines = [l for l in open(P(f)) if re.search(r"buffer size|moe.?cache|draft|mtp", l, re.I)][:25]
        if lines:
            out += [f"`{f}`", "```", "".join(lines).strip(), "```"]
out.append("")


# ---- long context, deterministic part ----
def findings(text):
    t = re.sub(r"^```(json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        return json.loads(t[t.find("{"): t.rfind("}") + 1]).get("findings", [])
    except Exception:
        return None


out += ["## Long context: planted bugs (automatic scoring; a separate judge model checks afterwards)", "",
        "| Model/config | Bundle | Prompt tok | Found | P1 SQL | P2 off-by-one | P3 lock | P4 cents/euros (2 files) | P5 None (2 files) | Findings outside the planted ones | Decode tok/s | Total s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in jl("longctx.jsonl"):
    gold = json.load(open(P(r["case"] + ".gold.json")))
    fs = findings(r.get("content"))
    if fs is None:
        out.append(f"| {r['label']} | {r['case']} | {r.get('prompt_tokens')} | invalid JSON | | | | | | | {r.get('decode_tps')} | {r.get('wall_s')} |"); continue
    hit = {}
    for k, g in gold["planted"].items():
        base = os.path.basename(g["file"])
        hit[k] = any(base in (f.get("file") or "") or base in (f.get("explanation") or "") for f in fs)
    planted_files = {os.path.basename(g["file"]) for g in gold["planted"].values()} | {os.path.basename(x) for x in gold["helper_files_not_defects"]}
    other = sum(1 for f in fs if not any(b in (f.get("file") or "") for b in planted_files))
    out.append(f"| {r['label']} | {r['case']} | {r.get('prompt_tokens')} | {sum(hit.values())}/5 | " + " | ".join("yes" if hit[k] else "no" for k in ("P1", "P2", "P3", "P4", "P5"))
               + f" | {other} | {r.get('decode_tps')} | {r.get('wall_s')} |")
out.append("")

# ---- small cases ----
q = jl("quality.jsonl")
if q:
    out += ["## Small cases (finding counts; a separate judge model evaluates the merit)", "", "| Case | " + " | ".join(sorted({r['label'] for r in q})) + " |", "|---|" + "---|" * len({r['label'] for r in q})]
    labs = sorted({r["label"] for r in q})
    for case in sorted({r["case"] for r in q}):
        cells = []
        for lab in labs:
            r = next((x for x in q if x["case"] == case and x["label"] == lab), None)
            fs = findings(r["content"]) if r else None
            cells.append("-" if r is None else ("invalid JSON" if fs is None else str(len(fs))))
        out.append(f"| {case} | " + " | ".join(cells) + " |")
open(P("SUMMARY.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
