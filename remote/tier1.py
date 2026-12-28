#!/usr/bin/env python3
"""Tier 1 harness: the crossover map of an offloaded MoE against GPU-resident models, resumable over several night windows
on a SHARED GPU server (stdlib only; it reuses the pilot's client, telemetry, GPU gate and docker launcher).

Stages (priority order T1B T1C T1E T1D T1A):  T1A accuracy on generated documents (9 models x 5 scenarios x 8K/16K/32K x 6 seeds),
T1B short requests, T1C concurrency (1/2/4/8, homogeneous and mixed), T1D MoE cache capacity x load mode,
T1E same-model MoE ablation (gpt-oss-20b resident vs experts forced to the CPU).

Shared-server rules (all enforced here, tested without a GPU):
  * RESUMABLE   <battery dir>/state.json records every finished cell; a new night skips them. Rows carry run_id, night, cell_id,
                attempt. Only the rows of an attempt that ended in a `cell_done` row are valid data (a yielded or cut attempt is not).
  * BLOCKS      the plan is a list of comparable blocks (tier1_plan.py); a night starts a block only when its estimate fits the time
                left, so nights end on block boundaries; a block longer than a night spans nights.
  * YIELD       before every request, and every `yield.watch_s` seconds during a cell, NVML is checked for a foreign compute process and
                Ollama /api/ps for a loaded model. If either shows up the cell is recorded YIELDED (not a failure), OUR container is
                removed, and the harness polls every `yield.poll_s` seconds until the GPU is free, up to the DEADLINE. It never unloads
                or touches anything it did not start.
  * DEADLINE    hard wall-clock end (--deadline-epoch) and --max-min; at the end the night is closed with a `night_end` row.
  * ONE CONTAINER at a time (qwen4-srv-<run id>, label qwen4.run=<run id>), lock taken by tier1.sh.

usage: tier1.py --run-dir DIR --config tier1.json --battery-dir DIR [--battery-id ID] [--stages "T1B T1C"] [--max-min 270]
                [--deadline-epoch E] [--corpus-dir D] [--mem-cap 22g]
"""
import argparse
import contextlib
import glob
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pilot
import tier1_plan as plan_mod
from pilot import OUT_ALT, OUT_ONE, TOPICS, fit_text

NEVER_TERMINAL = {"MODEL_MISSING", "GPU_BUSY", "DEADLINE", "YIELDED", "NO_CORPUS_DOC", "STOPPED"}
RETRY = {"ERROR", "TIMEOUT", "LOAD_FAILED", "NO_NGL_LOADS", "NO_FITTED_CACHE_SIZE"}      # terminal only after max_attempts


class Yielded(Exception):
    """A foreign GPU workload appeared: stop this cell, remove our container, wait."""


class DeadlineHit(Exception):
    pass


class Stopped(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------ battery
class Battery:
    """Shared state of all nights of one battery (JSON, written atomically after every cell)."""
    def __init__(self, directory, battery_id):
        self.dir, self.id = directory, battery_id
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, "state.json")
        self.data = dict(battery_id=battery_id, order_seed=None, waves=None, nights=[], done={}, fails={}, yields={}, seq={}, planned={},
                         ngl={}, max_ctx={}, tok={}, cache_mib={}, resident={})
        if os.path.exists(self.path):
            try:
                self.data.update(json.load(open(self.path)))
            except ValueError:
                pass

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=1, default=str)
        os.replace(tmp, self.path)

    def begin_night(self, run_id, start, deadline_epoch):
        self.data["nights"].append(dict(night=len(self.data["nights"]) + 1, run_id=run_id, start=start, deadline=deadline_epoch))
        self.save()
        return len(self.data["nights"])

    def next_attempt(self, cid):
        self.data["seq"][cid] = self.data["seq"].get(cid, 0) + 1
        return self.data["seq"][cid]


# --------------------------------------------------------------------------------------------------- yield detection
class OllamaWatch:
    """Models loaded in Ollama (/api/ps). An unreachable Ollama is not a blocker (NVML still guards the GPU)."""
    def __init__(self, url, fetch=None):
        self.url, self.fetch = url, fetch

    def loaded(self):
        if self.fetch:
            return list(self.fetch())
        if not self.url:
            return []
        try:
            with urllib.request.urlopen(self.url.rstrip("/") + "/api/ps", timeout=5) as r:
                return [m.get("name") or m.get("model") for m in json.load(r).get("models", [])]
        except (urllib.error.URLError, OSError, ValueError):
            return []


def resolve_ollama_blob(manifests_dir, ref, blobs_dir):
    """Blob path of an Ollama model from its manifest (e.g. library/qwen3/14b-q8_0); None when it cannot be resolved."""
    try:
        data = json.load(open(os.path.join(manifests_dir, ref)))
        layer = next(l for l in data["layers"] if str(l.get("mediaType", "")).endswith("image.model"))
        return os.path.join(blobs_dir, layer["digest"].replace(":", "-"))
    except (OSError, ValueError, KeyError, StopIteration):
        return None


def model_size_mib(path):
    path = os.path.expanduser(path)
    m = re.search(r"-(\d+)-of-(\d+)\.gguf$", path)
    files = sorted(glob.glob(re.sub(r"-\d+-of-(\d+)\.gguf$", r"-*-of-\1.gguf", path))) if m else [path]
    try:
        return sum(os.path.getsize(f) for f in files) / 1048576
    except OSError:
        return None


# ----------------------------------------------------------------------------------------------------------- the runner
class Tier1(pilot.Pilot):
    def __init__(self, cfg, run_dir, run_id, deadline, launcher, gate, telemetry, corpus, scorer, battery, ollama=None,
                 sleep=time.sleep, port=None, help_text=None, check_files=True):
        super().__init__(cfg, run_dir, run_id, deadline, launcher, gate, telemetry, corpus, scorer, port=port, sleep=sleep,
                         help_text=help_text, check_files=check_files)
        self.bat = battery
        self.state = battery.data
        self.out_path = os.path.join(run_dir, "tier1.jsonl")
        y = cfg.get("yield", {})
        self.poll_s, self.watch_s = y.get("poll_s", 60), y.get("watch_s", 30)
        self.ollama = ollama or OllamaWatch(cfg.get("ollama_url"))
        self.max_attempts = cfg.get("max_attempts", 2)
        self.cur_id, self.cur_attempt, self.night = None, 0, 0
        self.yield_evt, self.yield_reason = threading.Event(), ""
        self.night_failed, self.tried = {}, set()
        self._first_on_server, self._texts, self._base = set(), {}, {}
        self.resolve_paths()

    # ---- paths, rows, state -------------------------------------------------------------------------------------
    def resolve_paths(self):
        for m in self.cfg["models"]:
            if m.get("ollama_manifest"):
                m["path"] = resolve_ollama_blob(self.cfg.get("manifests_dir", ""), m["ollama_manifest"], self.cfg["blobs_dir"]) or ""

    def write(self, row):
        row = dict(row, run_id=self.run_id, night=self.night, battery=self.bat.id, ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if self.cur_id:
            row.setdefault("cell_id", self.cur_id)
            row.setdefault("attempt", self.cur_attempt)
        with self.lock, open(self.out_path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        return row

    def save_state(self):
        self.bat.save()

    # ---- yield / deadline ---------------------------------------------------------------------------------------
    def busy_check(self, own=""):
        """(busy, detail): a foreign NVML compute process, or any model loaded in Ollama. Fail-closed on the NVML query."""
        fb, fd = self.gate.foreign(own or "")
        ol = self.ollama.loaded()
        parts = ([f"gpu: {fd.replace(chr(10), ';')}"] if fb else []) + ([f"ollama: {','.join(map(str, ol))}"] if ol else [])
        return bool(fb or ol), " | ".join(parts)

    def own_pid(self, srv=None):
        srv = srv or self.server
        return (srv.vram.get("host_pid") or "") if srv else ""

    def signal_yield(self, why):
        if not self.yield_evt.is_set():
            self.yield_reason = why
            self.yield_evt.set()
            try:
                self.launcher.stop()          # our container only
            except Exception:                  # noqa: BLE001
                pass

    def checkpoint(self, srv=None, after=False):
        if self.stopped:
            raise Stopped()
        if self.yield_evt.is_set():
            raise Yielded(self.yield_reason)
        if after:
            return
        if self.deadline.expired():
            raise DeadlineHit()
        busy, why = self.busy_check(self.own_pid(srv))
        if busy:
            self.signal_yield(why)
            raise Yielded(why)

    @contextlib.contextmanager
    def watching(self, srv):
        stop, own = threading.Event(), self.own_pid(srv)

        def loop():
            while not stop.wait(self.watch_s):
                if self.stopped:
                    return
                busy, why = self.busy_check(own)
                if busy:
                    self.signal_yield(why)
                    return
        t = threading.Thread(target=loop, daemon=True)
        t.start()
        try:
            yield
        finally:
            stop.set(); t.join(2)

    def wait_gpu_free(self):
        """Poll until no foreign process and no Ollama model; up to the deadline (then DeadlineHit). Never touches the other workload."""
        announced = False
        while True:
            busy, detail = self.busy_check("")
            if not busy:
                return True
            if not announced:
                self.log(f"GPU not free ({detail}): waiting, polling every {self.poll_s}s")
                self.write(dict(phase="info", cell="wait-gpu", status="WAITING", reason=detail[:200])); announced = True
            if self.stopped:
                raise Stopped()
            if self.deadline.expired():
                raise DeadlineHit()
            self.sleep(self.poll_s)

    def request(self, srv, *, guard=True, **kw):
        if guard:
            self.checkpoint(srv)
        row = super().request(srv, **kw)
        if guard:
            self.checkpoint(srv, after=True)
        return row

    # ---- placement and context ----------------------------------------------------------------------------------
    def start_server(self, model, ngl, np_, ctx_total, variant=None):
        srv, why = super().start_server(model, ngl, np_, ctx_total, variant)
        if srv is not None:
            self.note_placement(srv)
        return srv, why

    def note_placement(self, srv):
        name, pl = srv.model["name"], dict(srv.placement)
        basis = "log"
        if pl.get("resident") is None and srv.vram.get("own_vram_mib") and srv.model.get("path"):
            size = model_size_mib(srv.model["path"])
            if size:
                pl["resident"] = srv.vram["own_vram_mib"] >= 0.9 * size; basis = "vram>=90% of file"
        if pl.get("resident") is not None:
            self.state["resident"][name] = pl["resident"]
        self._first_on_server.add(srv.id)
        self.write(dict(model=name, family=srv.model.get("family"), phase="info", cell="placement", status="OK", ngl=srv.ngl,
                        ctx_total=srv.ctx_total, np=srv.np, variant=srv.variant, load_s=srv.load_s, placement=pl, resident_basis=basis,
                        vram=srv.vram))

    def max_ctx(self, srv):
        name = srv.model["name"]
        v = self.state["max_ctx"].get(name) or srv.client.max_ctx() or srv.model.get("max_ctx")
        if v and self.state["max_ctx"].get(name) != v:
            self.state["max_ctx"][name] = int(v); self.save_state()
        return v

    # ---- corpus text --------------------------------------------------------------------------------------------
    def doc(self, doc_id):
        return next((d for d in self.corpus.docs if d["doc_id"] == doc_id), None)

    def base_text(self, scenario=None):
        if scenario not in self._base:
            docs = self.corpus.scenario(scenario) if scenario else self.corpus.docs
            self._base[scenario] = "\n\n".join(d["text"] for d in docs) or pilot.filler_text(20000, 7)
        return self._base[scenario]

    def text(self, srv, tokens, scenario=None, offset=0):
        base = self.base_text(scenario)
        k, need = (offset * 997) % max(1, len(base)), tokens * 6 + 1000
        s = base[k:k + need]
        if len(s) < need:
            s += "\n\n" + base[:need - len(s)]
        return fit_text(srv.client.count, s, tokens)

    def doc_text(self, srv, doc, tokens):
        key = (srv.id, doc["doc_id"], tokens)
        if key not in self._texts:
            self._texts[key] = fit_text(srv.client.count, doc["text"], tokens)
        return self._texts[key]

    # ---- ngl search per context and fitted cache ----------------------------------------------------------------
    def ngl_for(self, name, ctx):
        m = self.models[name]; s = m["ngl_search"]
        key = f"{name}@{ctx}"
        if key in self.state["ngl"]:
            return self.state["ngl"][key] or None
        known = {int(k.split("@")[1]): v for k, v in self.state["ngl"].items() if k.startswith(name + "@") and v}
        smaller = [v for c, v in known.items() if c <= ctx]
        larger = [v for c, v in known.items() if c >= ctx]
        hi_bound = min(smaller) if smaller else None
        first = hi_bound or m.get("ngl", 999)
        hint = max(larger) if larger and max(larger) < first else (s.get("hint") if hi_bound is None else None)

        def try_load(n):
            if self.deadline.expired():
                raise DeadlineHit()
            srv, why = self.start_server(m, n, 1, ctx)
            ok = srv is not None
            if not ok:
                busy, detail = self.busy_check("")
                if busy:                                   # the load failed because someone else took the VRAM: not a data point
                    raise Yielded(detail)
            else:
                ok = not srv.client.complete("Say OK.", 1, False, 120).get("error")
            self.write(dict(model=name, cell="ngl-probe", phase="probe", ngl=n, ctx_total=ctx, status="OK" if ok else "FAIL", reason=why,
                            load_s=srv.load_s if srv else None))
            self.stop_server()
            return ok
        ngl, probes = pilot.find_max_ngl(try_load, hi_bound or s.get("hi", 64), first, hint)
        self.write(dict(model=name, cell="ngl-search", phase="info", ctx_total=ctx, status="OK" if ngl is not None else "FAIL", ngl=ngl,
                        probes=probes))
        self.state["ngl"][key] = ngl or 0
        self.save_state()
        return ngl

    def fitted_cache_mib(self, name, ctx):
        key = f"{name}@{ctx}"
        if key in self.state["cache_mib"]:
            return self.state["cache_mib"][key]
        m = self.models[name]
        if self.check_files and not os.path.exists(os.path.expanduser(m["path"])):
            return None
        srv, _ = self.start_server(m, m.get("ngl", 999), 1, ctx)
        if srv is None:
            return None
        v = srv.placement.get("cache_mib")
        self.stop_server()
        if v:
            self.state["cache_mib"][key] = v; self.save_state()
        return v

    # ---- one cell ------------------------------------------------------------------------------------------------
    def spec_for(self, g, c):
        """Server spec of a group, built lazily (it may need the ngl search or the fitted cache size, which cost GPU time)."""
        name, p = g["model"], g["params"]
        m = self.models[name]
        if g["kind"] == "accuracy":
            ctx = plan_mod.ctx_for(p["doc_tokens"], p["n_predict"], p.get("margin", 512), cap=self.state["max_ctx"].get(name))
        else:
            ctx = p["ctx_total"]
        spec = dict(model=name, np=p.get("np", 1), ctx_total=ctx)
        if m.get("ngl_search"):
            ngl = self.ngl_for(name, ctx)
            if ngl is None:
                return dict(spec, skip="NO_NGL_LOADS")
            spec["ngl"] = ngl
        if g["kind"] == "cache":
            fit = self.fitted_cache_mib(p["fit_model"], ctx)
            if not fit:
                return dict(spec, skip="NO_FITTED_CACHE_SIZE")
            spec["variant"] = dict(cache_mib=int(fit * p["cache_fraction"]), load_mode=p["load_mode"])
        return spec

    def na_context(self, g, c):
        """Known before loading: the model's maximum context and this document's token count (both measured earlier)."""
        name, p = g["model"], c["params"]
        mx, tok = self.state["max_ctx"].get(name), self.state["tok"].get(name, {}).get(p["doc_id"])
        if mx and tok and tok + p["n_predict"] > mx:
            return dict(need_tokens=tok + p["n_predict"], max_ctx=mx)
        return None

    def attempt(self, g, c):
        if self.check_files and not os.path.exists(os.path.expanduser(self.models[g["model"]]["path"] or "/nonexistent")):
            return "MODEL_MISSING"
        if g["gid"] in self.night_failed:
            return self.night_failed[g["gid"]]
        if g["kind"] == "accuracy":
            d = self.doc(c["params"]["doc_id"])
            if d is None or not self.scorer:
                return "NO_CORPUS_DOC" if d is None else "NO_SCORER"
            na = self.na_context(g, c)
            if na:
                self.write(dict(model=g["model"], family=self.models[g["model"]].get("family"), stage="T1A", cell=c["name"], phase="score",
                                status="NA_CONTEXT", doc_id=d["doc_id"], scenario=d.get("scenario"), size=c["params"]["size"],
                                seed=c["params"]["seed"], **na))
                return "NA_CONTEXT"
        spec = self.spec_for(g, c)
        if spec.get("skip"):
            self.night_failed[g["gid"]] = spec["skip"]
            return spec["skip"]
        srv, why = self.ensure(spec)
        if srv is None:
            self.night_failed[g["gid"]] = why
            return why
        fn = getattr(self, "cell_" + g["kind"])
        with self.watching(srv):
            status = fn(srv, g, c)
        self.checkpoint(srv, after=True)
        return status

    def finish(self, g, c, status):
        cid = c["id"]
        base = status.split(":")[0]
        terminal = base not in NEVER_TERMINAL
        if base in RETRY or base == "FLAG_UNSUPPORTED":
            self.state["fails"][cid] = self.state["fails"].get(cid, 0) + 1
            terminal = self.state["fails"][cid] >= self.max_attempts
        self.write(dict(model=c["model"], stage=c["stage"], cell=c["name"], phase="cell_done", status=status, terminal=terminal,
                        planned_cell=cid))
        if terminal:
            self.state["done"][cid] = dict(status=status, night=self.night, run_id=self.run_id, attempt=self.cur_attempt,
                                           ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.save_state()

    def run_cell(self, g, c):
        while True:
            self.cur_id, self.cur_attempt = c["id"], self.bat.next_attempt(c["id"])
            self.yield_evt.clear()
            try:
                status = self.attempt(g, c)
            except Yielded as y:
                self.state["yields"][c["id"]] = self.state["yields"].get(c["id"], 0) + 1
                self.write(dict(model=c["model"], stage=c["stage"], cell=c["name"], phase="yield", status="YIELDED", reason=str(y)[:200]))
                self.log(f"YIELDED {c['id']}: {y}")
                self.stop_server(); self.save_state()
                self.wait_gpu_free()
                continue                                       # same cell again once the GPU is free (a new attempt)
            except (DeadlineHit, Stopped) as e:
                why = "DEADLINE" if isinstance(e, DeadlineHit) else "STOPPED"
                self.write(dict(model=c["model"], stage=c["stage"], cell=c["name"], phase="cell_done", status=why, terminal=False,
                                planned_cell=c["id"]))
                self.stop_server(); self.save_state()
                raise
            except Exception as e:                             # noqa: BLE001 - one broken cell must not end the night
                self.write(dict(model=c["model"], stage=c["stage"], cell=c["name"], phase="error", status="ERROR", error=repr(e)[:200]))
                status = "ERROR"
            self.finish(g, c, status)
            return status

    # ---- block selection and the night -----------------------------------------------------------------------
    def block_pending(self, b):
        return [c["id"] for g in b["groups"] for c in g["cells"] if c["id"] not in self.state["done"]]

    def block_minutes(self, b):
        return plan_mod.estimate(self.cfg, [b], self.state["done"])["blocks"][0]["gpu_min"]

    def pick_block(self, plan):
        night = self.cfg.get("night", {})
        cont, window, min_start = night.get("contingency", 1.15), night.get("window_min", 270), night.get("min_block_start_min", 30)
        left = max(0.0, self.deadline.remaining() / 60)
        cands = [b for b in plan if b["id"] not in self.tried and self.block_pending(b)]
        sized = [(b, self.block_minutes(b) * cont) for b in cands]
        for b, m in sized:
            if m <= left:
                return b
        for b, m in sized:
            if m > window and left >= min_start:               # larger than any night: runs until the deadline and resumes
                return b
        return None

    def run_block(self, b):
        self.log(f"== block {b['id']} ({len(self.block_pending(b))} cells pending, ~{self.block_minutes(b):.0f} GPU min, "
                 f"{max(0, self.deadline.remaining() / 60):.0f} min left)")
        for g in b["groups"]:
            for c in g["cells"]:
                if c["id"] in self.state["done"]:
                    continue
                if self.stopped:
                    raise Stopped()
                if self.deadline.expired():
                    raise DeadlineHit()
                self.run_cell(g, c)
        self.stop_server()

    def run(self, stages, plan=None):
        plan = plan or self.make_plan(stages)
        reason = "COMPLETE"
        try:
            while True:
                b = self.pick_block(plan)
                if b is None:
                    left = [x for x in plan if self.block_pending(x)]
                    reason = "COMPLETE" if not left else ("BLOCKS_TRIED" if all(x["id"] in self.tried for x in left) else "NO_BLOCK_FITS")
                    break
                self.tried.add(b["id"])
                self.run_block(b)
        except DeadlineHit:
            reason = "DEADLINE"
        except Stopped:
            reason = "STOPPED"
        finally:
            self.stop_server()
        pend = sum(len(self.block_pending(b)) for b in plan)
        done = len(self.state["done"])
        self.write(dict(phase="night_end", status=reason, cells_done_total=done, cells_pending=pend))
        self.log(f"NIGHT {self.night} END ({reason}): {done} cells done in total, {pend} pending")
        return reason

    def make_plan(self, stages):
        docs = [dict(doc_id=d["doc_id"], scenario=d.get("scenario"), size_target=d.get("size_target"), seed=d.get("seed")) for d in self.corpus.docs]
        seed = self.state.get("order_seed") or self.cfg.get("order_seed", 20261229)
        self.state["order_seed"] = seed
        if "T1C" in stages and not self.state.get("waves"):
            self.state["waves"] = plan_mod.choose_waves(self.cfg, docs, seed)
        plan = plan_mod.build_plan(self.cfg, docs, seed, self.state.get("waves"), stages)
        self.state["planned"] = {s: sum(len(g["cells"]) for b in plan if b["stage"] == s for g in b["groups"]) for s in stages}
        self.save_state()
        return plan

    # ---- cell bodies (each returns the final status string) ---------------------------------------------------
    def cell_accuracy(self, srv, g, c):
        p, name = c["params"], srv.model["name"]
        d = self.doc(p["doc_id"])
        prompt = self.p5_prompt(d)
        n = p["n_predict"]
        cnt = srv.client.count(srv.client.template(prompt))
        self.state["tok"].setdefault(name, {})[d["doc_id"]] = cnt
        mx = self.max_ctx(srv)
        base = dict(model=name, family=srv.model.get("family"), stage="T1A", cell=c["name"], rep=p["seed"], phase="score", doc_id=d["doc_id"],
                    scenario=p["scenario"], size=p["size"], seed=p["seed"], prompt_tokens=cnt, n_predict=n, max_ctx=mx, ctx_total=srv.ctx_total)
        if mx and cnt + n > mx:
            self.write(dict(base, status="NA_CONTEXT", need_tokens=cnt + n))
            return "NA_CONTEXT"
        if cnt + n > srv.ctx_total:                            # never a silent truncation
            self.write(dict(base, status="CTX_OVERFLOW", need_tokens=cnt + n))
            return "CTX_OVERFLOW"
        cold = srv.id in self._first_on_server
        self._first_on_server.discard(srv.id)
        row = self.request(srv, stage="T1A", cell=c["name"], rep=p["seed"], phase="timed", user=prompt, n_predict=n, fixed_output=False,
                           extra=dict(doc_id=d["doc_id"], scenario=p["scenario"], size=p["size"], seed=p["seed"], first_on_server=cold,
                                      warmup="skipped (accuracy stage)"))
        content = row.get("_content") or ""
        mk = srv.model.get("hidden_marker")
        answer = content.split(mk, 1)[1] if mk and mk in content else content
        res = self.scorer(answer, d["questions"]) if (row["status"] in ("OK", "TRUNCATED") or content) else {}
        valid = res.get("format", "NONE") != "NONE" and res.get("schema_ok", False)
        status = row["status"] if row["status"] != "OK" else ("OK" if valid else "INVALID_FORMAT")
        corr, tot = res.get("correct"), res.get("total")
        out = dict(base, status=status, correct=corr, total=tot, frac=round(corr / tot, 4) if corr is not None and tot else None,
                   format=res.get("format"), schema_ok=res.get("schema_ok"), per_question=res.get("per_question"), answer_head=answer[:200],
                   output_limit_hit=row.get("stop_type") == "limit", gen_tokens=row.get("gen_tokens"), hidden_tokens=row.get("hidden_tokens"),
                   visible_tokens=row.get("visible_tokens"), wall_s=row.get("wall_s"), ttft_s=row.get("ttft_s"),
                   prefill_tps=row.get("prefill_tps"), decode_tps=row.get("decode_tps"), energy_j=row.get("energy_j"),
                   resident=self.is_resident(name))
        if row.get("energy_j") and corr:
            out["j_per_correct"] = round(row["energy_j"] / corr, 1)
        self.write(out)
        os.makedirs(os.path.join(self.dir, "answers"), exist_ok=True)
        with open(os.path.join(self.dir, "answers", f"{name}-{d['doc_id']}.txt"), "w") as f:
            f.write(content)
        return status

    def cell_short(self, srv, g, c):
        p = c["params"]; L, O = p["input_tokens"], p["output_tokens"]
        mk = lambda: self.text(srv, L, offset=random.randrange(1000)) + "\n\nContinue the text."
        warm = self.prelude(srv, "T1B", f"T1B-{L}", mk, self.warm_cfg["cold_n_predict"])
        user = self.text(srv, L, offset=c["rep"] * 31 + L + O) + "\n\nContinue the text."
        row = self.request(srv, stage="T1B", cell=c["name"], rep=c["rep"], phase="timed", user=user, n_predict=O,
                           extra=dict(input_tokens_target=L, output_tokens_target=O, warmup=warm))
        return row["status"]

    def cell_concurrency(self, srv, g, c):
        sc, p = self.stage_cfg("T1C"), c["params"]
        n, w, mix = p["concurrency"], p["wave"], p["mix"]
        scen_all = ["A", "B", "C", "D", "E"]

        def pick(i):
            scen = sc.get("homogeneous_scenario", "B") if mix == "homogeneous" else scen_all[(i + w) % len(scen_all)]
            docs = [d for d in self.corpus.scenario(scen) if d.get("size_target") == sc.get("text_size", "8k")] or self.corpus.scenario(scen) or self.corpus.docs
            return scen, docs[(w * n + i) % len(docs)]
        picks = [pick(i) for i in range(n)]
        tail = "\n\nContinue the text above with a long, detailed story."
        mk = lambda: self.text(srv, sc["input_tokens"], offset=random.randrange(1000)) + tail
        warm = self.prelude(srv, "T1C", f"T1C-{sc['input_tokens']}", mk, self.warm_cfg["cold_n_predict"])
        users = [self.doc_text(srv, d, sc["input_tokens"]) + tail for _, d in picks]
        self.checkpoint(srv)
        busy0, _ = self.gate.foreign(self.own_pid(srv))
        barrier, rows = threading.Barrier(n), [None] * n

        def one(i):
            barrier.wait(30)
            rows[i] = self.request(srv, guard=False, stage="T1C", cell=c["name"], rep=w, phase="timed", user=users[i],
                                   n_predict=sc["output_tokens"], inventory=False,
                                   extra=dict(concurrency=n, mix=mix, wave=w, req_index=i, scenario=picks[i][0], doc_id=picks[i][1]["doc_id"], warmup=warm))
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(one, range(n)))
        self.checkpoint(srv, after=True)
        busy1, _ = self.gate.foreign(self.own_pid(srv))
        t0 = min(r["t_start"] for r in rows if r.get("t_start")); t1 = max(r["t_end"] for r in rows if r.get("t_end"))
        gen = sum(r.get("gen_tokens") or 0 for r in rows)
        win = self.tel.window(t0, t1)
        bad = [r["status"] for r in rows if r["status"] != "OK"]
        dur = t1 - t0
        tt = [r["ttft_s"] for r in rows if r.get("ttft_s")]
        out = dict(model=srv.model["name"], family=srv.model.get("family"), resident=self.is_resident(srv.model["name"]), stage="T1C", cell=c["name"],
                   rep=w, phase="wave", status="OK" if not bad else bad[0], concurrency=n, mix=mix, wave=w, n_requests=n, duration_s=round(dur, 3),
                   gen_tokens=gen, agg_tps=round(gen / dur, 2) if dur > 0 else None, mean_ttft_s=round(statistics.mean(tt), 3) if tt else None,
                   max_ttft_s=round(max(tt), 3) if tt else None, warmup=warm, foreign_gpu_before=busy0, foreign_gpu_after=busy1, **win)
        if win.get("energy_j") is not None and gen:
            out["j_per_1k_tokens"] = round(win["energy_j"] / gen * 1000, 1)
        self.write(out)
        return out["status"]

    def _long_output(self, srv, c, stage, extra):
        st, p = self.stage_cfg(stage), c["params"]
        wl = p["workload"]
        tail = OUT_ONE.format(topic=TOPICS[0]) if wl == "homogeneous" else OUT_ALT.format(topics=", ".join(TOPICS))
        mk = lambda: self.text(srv, st["input_tokens"], offset=random.randrange(1000)) + "\n\n" + tail
        warm = self.prelude(srv, stage, f"{stage}-{st['input_tokens']}", mk, self.warm_cfg["cold_n_predict"])
        user = self.text(srv, st["input_tokens"], offset=c["rep"] * 17 + (0 if wl == "homogeneous" else 5)) + "\n\n" + tail
        row = self.request(srv, stage=stage, cell=c["name"], rep=c["rep"], phase="timed", user=user, n_predict=st["output_tokens"],
                           extra=dict(workload=wl, warmup=warm, **extra))
        return row["status"]

    def cell_cache(self, srv, g, c):
        p = c["params"]
        return self._long_output(srv, c, "T1D", dict(cache_label=p["cache_label"], cache_mib=(srv.variant or {}).get("cache_mib"),
                                                      load_mode=p["load_mode"]))

    def cell_ablation(self, srv, g, c):
        m = srv.model
        return self._long_output(srv, c, "T1E", dict(ablation_of=m.get("ablation_of") or m["name"], placement=srv.placement,
                                                      resident_measured=self.state["resident"].get(m["name"])))


# ------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--config", required=True); ap.add_argument("--battery-dir", required=True)
    ap.add_argument("--battery-id", default="tier1"); ap.add_argument("--run-id", default=None)
    ap.add_argument("--stages", default=os.environ.get("TIER1_STAGES", ""))
    ap.add_argument("--max-min", type=float, default=float(os.environ.get("TIER1_MAX_MIN", 270)))
    ap.add_argument("--deadline-epoch", type=float, default=None)
    ap.add_argument("--corpus-dir", default=os.path.expanduser("~/qwen4-bench/corpus"))
    ap.add_argument("--models-dir", default=None); ap.add_argument("--mem-cap", default=os.environ.get("MEM_CAP", ""))
    args = ap.parse_args(argv)
    cfg = json.load(open(args.config))
    os.makedirs(os.path.join(args.run_dir, "answers"), exist_ok=True)
    run_id = args.run_id or os.path.basename(args.run_dir.rstrip("/"))
    order = cfg.get("stage_order", plan_mod.STAGE_ORDER)
    stages = [s for s in (args.stages.replace(",", " ").split() or order) if s in cfg["stages"]]
    image = f"qwen4-llamacpp:{cfg.get('image_tag', 'b13729')}"
    cmds = open(os.path.join(args.run_dir, "commands.txt"), "a")
    launcher = pilot.DockerLauncher(image, f"qwen4-srv-{run_id}", run_id, os.path.expanduser(args.models_dir or cfg["models_dir"]), cfg["blobs_dir"],
                                    args.mem_cap, cfg.get("port", 18099), lambda c: (cmds.write(c + "\n"), cmds.flush()))
    help_text = subprocess.run(["docker", "run", "--rm", "--gpus", "all", image, "--help"], capture_output=True, text=True).stdout
    tel = pilot.Telemetry(args.run_dir); tel.start()
    corpus = pilot.Corpus(args.corpus_dir)
    bat = Battery(args.battery_dir, args.battery_id)
    deadline = pilot.Deadline(args.max_min, args.deadline_epoch)
    t = Tier1(cfg, args.run_dir, run_id, deadline, launcher, pilot.Gate(), tel, corpus, pilot.load_scorer(args.corpus_dir), bat,
              help_text=help_text or None)
    t.night = bat.begin_night(run_id, time.time(), deadline.end)
    json.dump(dict(battery_id=args.battery_id, night=t.night, run_id=run_id, state=bat.path), open(os.path.join(args.run_dir, "battery.json"), "w"))
    pilot.manifest(args, cfg, args.run_dir, image, dict(stages=stages, night=t.night, corpus_docs=[d["doc_id"] for d in corpus.docs], scorer=bool(t.scorer)))
    signal.signal(signal.SIGTERM, lambda *_: setattr(t, "stopped", True))
    try:
        t.run(stages)
    finally:
        t.stop_server(); tel.stop()
    t.log(f"TIER1 NIGHT END: {args.run_dir}")


if __name__ == "__main__":
    main()
