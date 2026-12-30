#!/usr/bin/env python3
"""Pilot harness: where does an offloaded MoE (Qwen4) lose against models that live entirely on the GPU?

Runs ON the GPU server (stdlib only), one llama-server container at a time, stages P0 P1 P4 P3 P5 P2 in priority order,
under a hard deadline; unfinished cells are written as NOT_RUN. Output: <run dir>/pilot.jsonl (one line per request or wave),
telemetry files, manifest.json, commands.txt, server-*.log, state.json.
English prompts by rule. Every timed request: unique nonce first line + cache_prompt=false (no prefix reuse); the first
request of a fresh server is recorded as `cold`, then conditioning requests until two consecutive prefill rates differ <= 5 %
(max 5, else UNSTABLE). GPU energy is GPU-only (nvidia-smi power.draw integrated over the request window).

usage: pilot.py --run-dir DIR --config pilot.json [--stages P0,P1,...] [--max-min 120] [--deadline-epoch E] [--corpus-dir D]
"""
import argparse
import importlib.util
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
import uuid
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE_ORDER = ["P0", "P1", "P4", "P3", "P5", "P2"]
BASE_FLAGS = {"-m", "-ngl", "-c", "-np", "-t", "--host", "--port", "--metrics", "--jinja", "-ot"}   # always accepted by the server
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, seed=42)
OUT_ONE = ("Using the document above as background, write one long, detailed essay about a single topic: {topic}. "
           "Stay on that one topic from start to end and do not stop early.")
OUT_ALT = ("Using the document above as background, write one long document that alternates between these four unrelated "
           "topics, switching topic at every paragraph and cycling through them in order: {topics}. Do not stop early.")
TOPICS = ["marine biology", "medieval history", "tax accounting", "rocket engines"]
FILLER = ("river stone market lantern copper garden window harbor letter engine meadow bridge candle orchard ledger "
          "violin quarry salt thread anchor basket forest mirror kettle shadow ribbon furnace valley compass").split()


# ---------------------------------------------------------------------------------------------- small pure helpers
def make_nonce():
    return uuid.uuid4().hex[:16]


def with_nonce(user, nonce=None):
    n = nonce or make_nonce()
    return n, f"[request id {n}]\n{user}"


def warmup_state(rates, tol=0.05, min_n=2, max_n=5):
    """CONTINUE | STABLE | UNSTABLE. Stable = two consecutive comparable prefill rates differ by <= tol (relative to the
    smaller one), after at least min_n conditioning requests; UNSTABLE when max_n requests did not get there."""
    n = len(rates)
    if n >= min_n:
        a, b = rates[-2], rates[-1]
        if a and b and (max(a, b) - min(a, b)) / min(a, b) <= tol:
            return "STABLE"
    return "UNSTABLE" if n >= max_n else "CONTINUE"


class Deadline:
    """Hard total deadline: start + max_min minutes, or an absolute epoch, whichever comes first."""
    def __init__(self, max_min, deadline_epoch=None, now=time.time):
        self.now = now
        self.start = now()
        self.end = self.start + max_min * 60
        if deadline_epoch:
            self.end = min(self.end, deadline_epoch)

    def remaining(self):
        return self.end - self.now()

    def expired(self):
        return self.remaining() <= 0


def integrate_energy(samples, t0, t1, max_gap=3.0):
    """Joules = integral of power (W) over [t0, t1]; samples = sorted [(epoch, watts)]. Linear interpolation inside the
    series, power held constant up to max_gap seconds beyond its ends. None when the window is not covered."""
    pts = sorted({t: w for t, w in samples if w is not None}.items())       # one reading per timestamp, in time order
    if not pts or t1 <= t0:
        return None
    if t0 < pts[0][0] - max_gap or t1 > pts[-1][0] + max_gap:
        return None

    def at(t):
        if t <= pts[0][0]:
            return pts[0][1]
        if t >= pts[-1][0]:
            return pts[-1][1]
        for (ta, wa), (tb, wb) in zip(pts, pts[1:]):
            if ta <= t <= tb:
                return wa if tb == ta else wa + (wb - wa) * (t - ta) / (tb - ta)
        return pts[-1][1]
    knots = [t0] + [t for t, _ in pts if t0 < t < t1] + [t1]
    return sum((b - a) * (at(a) + at(b)) / 2 for a, b in zip(knots, knots[1:]))


def find_max_ngl(try_load, hi=64, first=999, hint=None):
    """Largest -ngl for which try_load(ngl) is True. Probes `first` (all layers) once, then an optional hint, then bisects
    [0, hi]. Returns (ngl or None, probes[(ngl, ok)])."""
    probes = []

    def probe(n):
        ok = bool(try_load(n)); probes.append((n, ok)); return ok
    if probe(first):
        return first, probes
    lo, top, found = 0, hi, None
    if hint is not None and 0 < hint <= top:
        if probe(hint):
            lo, found = hint, hint
        else:
            top = hint - 1
    while lo < top:
        mid = (lo + top + 1) // 2
        if probe(mid):
            lo, found = mid, mid
        else:
            top = mid - 1
    if found is None:
        return (0, probes) if probe(0) else (None, probes)
    return found, probes


def parse_placement(log):
    """From a llama-server log: layers offloaded, whether the model is fully resident, and the MoE cache size in MiB."""
    out = {"offloaded": None, "resident": None, "cache_mib": None}
    m = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers", log)
    if m:
        n, t = map(int, m[-1]); out["offloaded"] = [n, t]; out["resident"] = (n == t)
    for pat in (r"--moe-cache-mib\s+(\d+)", r"moe[-_ ]cache[^\n]*?(\d+(?:\.\d+)?)\s*MiB", r"cache size[^\n]*?(\d+(?:\.\d+)?)\s*MiB"):
        c = re.findall(pat, log, re.I)
        if c:
            out["cache_mib"] = float(c[-1]); break
    return out


def parse_gpu_line(line):
    """nvidia-smi csv: timestamp, power.draw, utilization.gpu, memory.used, clocks.sm, clocks.mem, temperature.gpu"""
    p = [x.strip() for x in line.split(",")]
    if len(p) < 7:
        return None
    stamp, frac = p[0], 0.0
    try:
        if "." in stamp:
            stamp, f = stamp.split(".", 1); frac = float("0." + f)
        ts = time.mktime(time.strptime(stamp, "%Y/%m/%d %H:%M:%S")) + frac
    except ValueError:
        return None

    def num(x):
        try: return float(x)
        except ValueError: return None
    return ts, dict(power=num(p[1]), util=num(p[2]), mem=num(p[3]), clk_sm=num(p[4]), clk_mem=num(p[5]), temp=num(p[6]))


def parse_dmon_line(line, ref_epoch):
    """nvidia-smi dmon -s t -o T: 'HH:MM:SS gpu rx tx' (MB/s). Local time of day anchored to ref_epoch's date."""
    p = line.split()
    if len(p) < 4 or not re.fullmatch(r"\d\d:\d\d:\d\d", p[0]):
        return None
    try:
        h, m, s = map(int, p[0].split(":")); rx, tx = float(p[2]), float(p[3])
    except ValueError:
        return None
    d = time.localtime(ref_epoch)
    t = time.mktime((d.tm_year, d.tm_mon, d.tm_mday, h, m, s, 0, 0, -1))
    if t > ref_epoch + 60:
        t -= 86400
    return t, rx, tx


def fit_text(count, text, target, tol=0.98):
    """Longest prefix of text with count(prefix) <= target and >= tol*target (text is repeated if too short).
    Only a window of about 5 characters per token is sent to the tokenizer, never the whole corpus."""
    n = max(256, target * 5)
    t = text[:n]
    while count(t) < target:
        if len(t) >= len(text):
            text = text + "\n\n" + text
        n *= 2
        t = text[:n]
    lo, hi = 0, len(t)
    best = t[:1]
    while lo <= hi:
        mid = (lo + hi) // 2
        c = count(t[:mid])
        if c <= target:
            best, lo = t[:mid], mid + 1
            if c >= tol * target:
                break
        else:
            hi = mid - 1
    return best


def filler_text(n_words, seed=0):
    rng = random.Random(seed)
    return " ".join(rng.choice(FILLER) for _ in range(n_words))


def validate_flags(flags, help_text):
    """Flags (tokens starting with '-') that this llama-server build does not list in --help. Basic flags are always fine."""
    return [f for f in flags if f.startswith("-") and f not in BASE_FLAGS and not re.fullmatch(r"-?\d+(\.\d+)?", f)
            and not re.search(r"(^|[\s,\[])" + re.escape(f) + r"(\s|,|$|\])", help_text)]


def build_flags(model, ngl, np_, ctx_total, port, variant=None):
    variant = variant or {}
    mf = list(model.get("flags", []))
    if "load_mode" in variant and "--load-mode" in mf:
        i = mf.index("--load-mode"); del mf[i:i + 2]
    if "cache_mib" in variant and "--moe-cache-mib" in mf:
        i = mf.index("--moe-cache-mib"); del mf[i:i + 2]
    f = ["-ngl", str(ngl), "-c", str(ctx_total), "-np", str(np_), "-t", "8", "--host", "127.0.0.1", "--port", str(port),
         "--metrics", "--jinja"] + mf
    if "cache_mib" in variant:
        f += ["--moe-cache-mib", str(int(variant["cache_mib"]))]
    if "load_mode" in variant:
        f += ["--load-mode", variant["load_mode"]]
    return f


def request_status(res, n_predict, fixed_output):
    if res.get("error"):
        return res["error_kind"]
    if res.get("server_truncated"):
        return "TRUNCATED"
    exp, ev = res.get("expected_prompt_tokens"), res.get("evaluated_prompt_tokens")
    if exp and ev is not None and ev < 0.98 * exp:
        return "TRUNCATED"
    if not res.get("gen_tokens"):
        return "EMPTY_OUTPUT"
    if fixed_output and res["gen_tokens"] != n_predict:
        return "SHORT_OUTPUT"
    return "OK"


# --------------------------------------------------------------------------------------------------- corpus and text
class Corpus:
    def __init__(self, corpus_dir):
        self.dir = corpus_dir
        self.docs = []
        out = os.path.join(corpus_dir or "", "out")
        if corpus_dir and os.path.isdir(out):
            for f in sorted(os.listdir(out)):
                if f.endswith(".json"):
                    try:
                        d = json.load(open(os.path.join(out, f)))
                        if d.get("text") and d.get("doc_id"):
                            self.docs.append(d)
                    except (OSError, ValueError):
                        pass
        self.docs.sort(key=lambda d: (d.get("scenario", ""), d.get("seed", 0), d["doc_id"]))

    def scenario(self, s):
        return [d for d in self.docs if d.get("scenario") == s]

    def pool(self, scenario=None, offset=0):
        docs = self.scenario(scenario) if scenario else self.docs
        text = "\n\n".join(d["text"] for d in docs) or filler_text(20000, 7)
        k = (offset * 997) % max(1, len(text))
        return text[k:] + "\n\n" + text[:k]


def load_scorer(corpus_dir):
    path = os.path.join(corpus_dir or "", "score.py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("corpus_score", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.score


# ------------------------------------------------------------------------------------------------------- llama client
class Llama:
    def __init__(self, url, sampling, template_kwargs=None, hidden_marker=None):
        self.url, self.sampling, self.tk, self.marker = url, sampling, template_kwargs or {}, hidden_marker

    def _post(self, path, body, timeout):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

    def count(self, text):
        with self._post("/tokenize", {"content": text}, 120) as r:
            return len(json.load(r)["tokens"])

    def _get(self, path, timeout=10):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.load(r)

    def max_ctx(self):
        """Trained context length of the loaded model (n_ctx_train) from /v1/models, then /props; None when the server does not say."""
        for path, pick in (("/v1/models", lambda j: j["data"][0]["meta"]["n_ctx_train"]),
                           ("/props", lambda j: j["model_meta"]["n_ctx_train"])):
            try:
                v = int(pick(self._get(path)))
                if v > 0:
                    return v
            except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError, TypeError):
                pass
        return None

    def template(self, user):
        with self._post("/apply-template", {"messages": [{"role": "user", "content": user}], "chat_template_kwargs": self.tk}, 120) as r:
            return json.load(r)["prompt"]

    def complete(self, user, n_predict, ignore_eos, timeout):
        """One streamed /completion. Template and token count are done before the clock starts."""
        res = {"error": None}
        try:
            prompt = self.template(user)
            res["expected_prompt_tokens"] = self.count(prompt)
            body = dict(prompt=prompt, n_predict=n_predict, stream=True, cache_prompt=False, ignore_eos=ignore_eos,
                        repeat_penalty=1.0, **self.sampling)
            stamps, out, tm, final, hidden_at, seen = [], [], {}, {}, None, ""
            res["t_start"] = time.time(); t0 = time.perf_counter()
            with self._post("/completion", body, timeout) as r:
                for raw in r:
                    line = raw.decode().strip()
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    ev = json.loads(line[5:])
                    if ev.get("content"):
                        stamps.append(time.perf_counter() - t0); out.append(ev["content"]); seen += ev["content"]
                        if self.marker and hidden_at is None and self.marker in seen:
                            hidden_at = len(stamps)
                    if ev.get("timings"):
                        tm = ev["timings"]
                    if ev.get("stop") or "tokens_evaluated" in ev:
                        final = ev
            wall = time.perf_counter() - t0; res["t_end"] = time.time()
        except TimeoutError:
            return dict(res, error="timeout", error_kind="TIMEOUT", t_start=res.get("t_start", time.time()), t_end=time.time())
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            kind = "TIMEOUT" if "timed out" in str(e) else "ERROR"
            return dict(res, error=str(e)[:200], error_kind=kind, t_start=res.get("t_start", time.time()), t_end=time.time())
        gen = tm.get("predicted_n") or final.get("tokens_predicted") or len(stamps)
        itl = [b - a for a, b in zip(stamps, stamps[1:])]
        ms = lambda v: round(v * 1000, 2)
        res.update(
            wall_s=round(wall, 3), ttft_s=round(stamps[0], 3) if stamps else None, gen_tokens=gen,
            evaluated_prompt_tokens=final.get("tokens_evaluated", tm.get("prompt_n")),
            prefill_tps=tm.get("prompt_per_second"), decode_tps=tm.get("predicted_per_second"),
            itl_mean_ms=ms(statistics.mean(itl)) if itl else None,
            itl_p50_ms=ms(statistics.median(itl)) if itl else None,
            itl_p95_ms=ms(sorted(itl)[int(0.95 * (len(itl) - 1))]) if itl else None,
            itl_max_ms=ms(max(itl)) if itl else None,
            server_truncated=bool(final.get("truncated")), stop_type=final.get("stop_type"), content="".join(out))
        if self.marker:
            res["hidden_marker_seen"] = hidden_at is not None
            res["hidden_tokens"] = min(hidden_at, gen) if hidden_at is not None else None
            res["visible_tokens"] = gen - res["hidden_tokens"] if hidden_at is not None else None
            if res["visible_tokens"] is not None and wall > 0:
                res["visible_tps_wall"] = round(res["visible_tokens"] / wall, 2)
        return res


# --------------------------------------------------------------------------------------------------------- telemetry
class Telemetry:
    """nvidia-smi at 1 s (power, utilisation, memory, clocks, temperature), dmon (PCIe rx/tx) and vmstat, per-request windows."""
    def __init__(self, run_dir, popen=subprocess.Popen):
        self.dir, self.popen, self.procs = run_dir, popen, []
        self.gpu, self.pcie, self._pos = [], [], {"gpu": 0, "pcie": 0}
        self._lock = threading.Lock()   # request threads of a concurrency stage share one reader: read each line once

    def start(self):
        specs = [("telemetry-gpu.csv", ["nvidia-smi", "--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu",
                                        "--format=csv,noheader,nounits", "-lms", "1000"]),
                 ("telemetry-pcie.txt", ["nvidia-smi", "dmon", "-s", "t", "-d", "1", "-o", "T"]),
                 ("telemetry-vmstat.txt", ["vmstat", "-n", "-t", "1"])]
        for name, cmd in specs:
            try:
                self.procs.append(self.popen(cmd, stdout=open(os.path.join(self.dir, name), "w"), stderr=subprocess.DEVNULL))
            except OSError:
                pass

    def stop(self):
        for p in self.procs:
            try: p.terminate()
            except OSError: pass

    def _read(self, name, key, parse):
        path = os.path.join(self.dir, name)
        if not os.path.exists(path):
            return
        with open(path) as f:
            f.seek(self._pos[key]); data = f.read()
        end = data.rfind("\n")
        if end < 0:
            return
        self._pos[key] += len(data[:end + 1].encode())
        for line in data[:end].splitlines():
            r = parse(line)
            if r:
                (self.gpu if key == "gpu" else self.pcie).append(r)

    def refresh(self):
        with self._lock:
            self._read("telemetry-gpu.csv", "gpu", parse_gpu_line)
            self._read("telemetry-pcie.txt", "pcie", lambda l: parse_dmon_line(l, time.time()))

    def window(self, t0, t1):
        """Energy (J, GPU-only) and summary of the samples in [t0, t1]. Waits briefly for the sample after t1."""
        if not self.procs:
            return {}
        for _ in range(8):
            self.refresh()
            with self._lock:
                done = bool(self.gpu) and self.gpu[-1][0] >= t1
            if done:
                break
            time.sleep(0.4)
        with self._lock:
            gpu, pcie = list(self.gpu), list(self.pcie)
        inside = [d for t, d in gpu if t0 <= t <= t1]
        e = integrate_energy([(t, d["power"]) for t, d in gpu], t0, t1)
        pc = [(rx, tx) for t, rx, tx in pcie if t0 <= t <= t1]
        w = {"energy_j": round(e, 2) if e is not None else None, "gpu_samples": len(inside)}
        if inside:
            col = lambda k: [d[k] for d in inside if d[k] is not None]
            w.update(power_mean_w=round(statistics.mean(col("power")), 1) if col("power") else None,
                     util_mean=round(statistics.mean(col("util")), 1) if col("util") else None,
                     mem_max_mib=max(col("mem")) if col("mem") else None, clk_sm_max=max(col("clk_sm")) if col("clk_sm") else None,
                     temp_max=max(col("temp")) if col("temp") else None)
        if pc:
            w.update(pcie_rx_mb=round(sum(r for r, _ in pc), 1), pcie_rx_mean_mbs=round(statistics.mean(r for r, _ in pc), 1),
                     pcie_rx_max_mbs=max(r for r, _ in pc), pcie_tx_mb=round(sum(t for _, t in pc), 1))
        return w


class NullTelemetry:
    def start(self): pass
    def stop(self): pass
    def window(self, t0, t1): return {}


# ------------------------------------------------------------------------------------------------------- GPU + docker
GATE_SH = '. "$1"; gpu_foreign "$2"'


class Gate:
    """NVML inventory through gpu_inventory.sh (fail-closed: a failing query means busy)."""
    def __init__(self, script=None):
        self.script = script or os.path.join(HERE, "gpu_inventory.sh")

    def foreign(self, own_pids=""):
        r = subprocess.run(["bash", "-c", GATE_SH, "_", self.script, own_pids], capture_output=True, text=True)
        return r.returncode == 0, r.stdout.strip()      # rc 0 = BUSY

    def inventory(self):
        r = subprocess.run(["bash", "-c", '. "$1"; gpu_inventory || echo "(NVML query failed)"', "_", self.script], capture_output=True, text=True)
        return r.stdout.strip()

    def vram_by_pid(self):
        out = {}
        for line in self.inventory().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 3 and p[0].isdigit() and p[2].isdigit():
                out[p[0]] = int(p[2])
        return out


class DockerLauncher:
    def __init__(self, image, name, run_id, models_dir, blobs_dir, mem_cap, port, log_cmd):
        self.image, self.name, self.run_id, self.port, self.log_cmd = image, name, run_id, port, log_cmd
        self.models_dir, self.blobs_dir, self.mem_cap = models_dir, blobs_dir, mem_cap

    def container_path(self, host):
        if host.startswith(self.blobs_dir.rstrip("/") + "/"):
            return "/blobs/" + host[len(self.blobs_dir.rstrip("/")) + 1:]
        if host.startswith(self.models_dir.rstrip("/") + "/"):
            return "/models/" + host[len(self.models_dir.rstrip("/")) + 1:]
        return host

    def start(self, model_path, flags):
        cmd = ["docker", "run", "-d", "--name", self.name, "--label", f"qwen4.run={self.run_id}", "--gpus", "all", "--network", "host"]
        if self.mem_cap:
            cmd += ["--memory", self.mem_cap, "--memory-swap", self.mem_cap]
        cmd += ["--ulimit", "memlock=-1:-1", "-v", f"{self.models_dir}:/models:ro", "-v", f"{self.blobs_dir}:/blobs:ro",
                self.image, "-m", self.container_path(model_path)] + flags
        self.log_cmd(" ".join(cmd))
        subprocess.run(cmd, check=True, capture_output=True)

    def alive(self):
        return bool(subprocess.run(["docker", "ps", "-q", "--filter", f"name=^{self.name}$"], capture_output=True, text=True).stdout.strip())

    def logs(self):
        r = subprocess.run(["docker", "logs", self.name], capture_output=True, text=True)
        return r.stdout + r.stderr

    def host_pid(self):
        return subprocess.run(["docker", "inspect", "-f", "{{.State.Pid}}", self.name], capture_output=True, text=True).stdout.strip()

    def stop(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        time.sleep(3)


class Server:
    _n = 0

    def __init__(self, key, model, ngl, np_, ctx_total, variant, url, client, load_s, log, placement, vram):
        Server._n += 1
        self.id = Server._n
        self.key, self.model, self.ngl, self.np, self.ctx_total, self.variant = key, model, ngl, np_, ctx_total, variant
        self.url, self.client, self.load_s, self.log, self.placement, self.vram = url, client, load_s, log, placement, vram
        self.warm = {}


# ------------------------------------------------------------------------------------------------------------ the pilot
class Cell:
    def __init__(self, stage, model, name, rep, spec, fn):
        self.stage, self.model, self.name, self.rep, self.spec, self.fn = stage, model, name, rep, spec, fn


class Pilot:
    def __init__(self, cfg, run_dir, run_id, deadline, launcher, gate, telemetry, corpus, scorer=None, port=None,
                 sleep=time.sleep, help_text=None, check_files=True):
        self.cfg, self.dir, self.run_id, self.deadline = cfg, run_dir, run_id, deadline
        self.launcher, self.gate, self.tel, self.corpus, self.scorer = launcher, gate, telemetry, corpus, scorer
        self.port = port or cfg.get("port", 18099)
        self.models = {m["name"]: m for m in cfg["models"]}
        self.sampling = dict(SAMPLING, **cfg.get("sampling", {}))
        self.sleep, self.help_text, self.check_files = sleep, help_text, check_files
        self.lock = threading.Lock()
        self.server = None
        self.stopped = False
        self.state_path = os.path.join(run_dir, "state.json")
        self.state = {"ngl": {}, "cache_mib": {}, "resident": {}}
        prior = os.environ.get("PILOT_STATE")
        for p in (prior, self.state_path):
            if p and os.path.exists(p):
                try: self.state.update(json.load(open(p)))
                except ValueError: pass
        self.warm_cfg = dict(dict(min=2, max=5, tol=0.05, cold_n_predict=64, cond_n_predict=8), **cfg.get("warmup", {}))
        self.timeouts = dict(dict(load_s=900, request_s=600, wait_gpu_s=1800), **cfg.get("timeouts", {}))

    # ---- output -------------------------------------------------------------------------------------------------
    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)

    def write(self, row):
        row = dict(row, run_id=self.run_id, ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with self.lock, open(os.path.join(self.dir, "pilot.jsonl"), "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        return row

    def save_state(self):
        json.dump(self.state, open(self.state_path, "w"), indent=1)

    def not_run(self, cell, reason):
        m = self.models.get(cell.model, {})
        return self.write(dict(model=cell.model, family=m.get("family"), resident=self.is_resident(cell.model), stage=cell.stage,
                               cell=cell.name, rep=cell.rep, phase="timed", status="NOT_RUN", reason=reason))

    def is_resident(self, model):
        r = self.state["resident"].get(model)
        return r if r is not None else self.models[model].get("resident")

    # ---- server lifecycle ---------------------------------------------------------------------------------------
    def stop_server(self):
        if self.server is None:
            return
        s, self.server = self.server, None
        try:
            open(os.path.join(self.dir, f"server-{s.model['name']}-{s.id}.log"), "w").write(self.launcher.logs())
        except OSError:
            pass
        self.launcher.stop()

    def wait_gpu_free(self):
        waited = 0
        while True:
            busy, detail = self.gate.foreign("")
            if not busy:
                return True
            if waited >= self.timeouts["wait_gpu_s"] or self.deadline.expired():
                self.log(f"GPU busy ({detail.replace(chr(10), ';')}): giving up after {waited}s")
                return False
            self.sleep(15); waited += 15

    def start_server(self, model, ngl, np_, ctx_total, variant=None):
        """Start one llama-server; returns Server or (None, reason)."""
        self.stop_server()
        if self.help_text is not None:
            bad = validate_flags(model.get("flags", []), self.help_text)
            if bad:
                return None, "FLAG_UNSUPPORTED:" + ",".join(bad)
        if not self.wait_gpu_free():
            return None, "GPU_BUSY"
        flags = build_flags(model, ngl, np_, ctx_total, self.port, variant)
        t0 = time.time()
        try:
            self.launcher.start(os.path.expanduser(model["path"]), flags)
        except (subprocess.CalledProcessError, OSError) as e:
            return None, "LOAD_FAILED:" + str(e)[:80]
        url = f"http://127.0.0.1:{self.port}"
        limit = min(self.timeouts["load_s"], max(30, self.deadline.remaining()))
        ok = False
        while time.time() - t0 < limit:
            try:
                with urllib.request.urlopen(url + "/health", timeout=3) as r:
                    if r.status == 200:
                        ok = True; break
            except (urllib.error.URLError, OSError):
                pass
            if not self.launcher.alive():
                break
            self.sleep(0.5)
        log = self.launcher.logs()
        if not ok:
            open(os.path.join(self.dir, f"server-{model['name']}-failed-ngl{ngl}.log"), "w").write(log)
            self.launcher.stop()
            return None, "LOAD_FAILED"
        load_s = round(time.time() - t0, 1)
        pid = self.launcher.host_pid()
        vram = self.gate.vram_by_pid()
        client = Llama(url, self.sampling, model.get("template_kwargs"), model.get("hidden_marker"))
        srv = Server((model["name"], ngl, np_, ctx_total, json.dumps(variant, sort_keys=True)), model, ngl, np_, ctx_total,
                     variant, url, client, load_s, log, parse_placement(log),
                     {"host_pid": pid, "own_vram_mib": vram.get(pid), "apps": vram})
        self.server = srv
        return srv, None

    def ensure(self, spec):
        """Server for the spec; reuses the running one when the key is identical."""
        model = self.models[spec["model"]]
        ngl = spec.get("ngl") or self.state["ngl"].get(model["name"]) or model.get("ngl", 999)
        key = (model["name"], ngl, spec["np"], spec["ctx_total"], json.dumps(spec.get("variant"), sort_keys=True))
        if self.server is not None and self.server.key == key and self.launcher.alive():
            return self.server, None
        return self.start_server(model, ngl, spec["np"], spec["ctx_total"], spec.get("variant"))

    # ---- one request --------------------------------------------------------------------------------------------
    def request(self, srv, *, stage, cell, rep, phase, user, n_predict, fixed_output=True, extra=None, inventory=True):
        nonce, text = with_nonce(user)
        if inventory:
            before_busy, before = self.gate.foreign(srv.vram.get("host_pid") or "")
        timeout = max(30, min(self.timeouts["request_s"], self.deadline.remaining() + 60))
        res = srv.client.complete(text, n_predict, fixed_output, timeout)
        row = dict(model=srv.model["name"], family=srv.model.get("family"), resident=self.is_resident(srv.model["name"]),
                   stage=stage, cell=cell, rep=rep, phase=phase, nonce=nonce, n_predict=n_predict, np=srv.np, ngl=srv.ngl,
                   ctx_total=srv.ctx_total)
        row.update({k: v for k, v in res.items() if k not in ("content", "error_kind")})
        row["status"] = request_status(res, n_predict, fixed_output)
        row["content_head"] = (res.get("content") or "")[:160]
        if inventory:
            after_busy, after = self.gate.foreign(srv.vram.get("host_pid") or "")
            row.update(foreign_gpu_before=before_busy, foreign_gpu_after=after_busy)
            with open(os.path.join(self.dir, "gpu-inventory.log"), "a") as f:
                f.write(f"== {stage} {cell} {phase} before: {before!r} after: {after!r}\n")
        if res.get("t_start") and res.get("t_end"):
            w = self.tel.window(res["t_start"], res["t_end"]); row.update(w)
            if w.get("energy_j") is not None and row.get("gen_tokens"):
                row["j_per_1k_tokens"] = round(w["energy_j"] / row["gen_tokens"] * 1000, 1)
        row.update(extra or {})
        self.write(row)
        return dict(row, _content=res.get("content"))

    def prelude(self, srv, stage, shape, make_user, cold_n):
        """First request of a fresh server (cold), then conditioning until two consecutive prefill rates agree within 5 %."""
        key = (srv.id, shape)
        if key in srv.warm:
            return srv.warm[key]
        w = self.warm_cfg
        self.request(srv, stage=stage, cell=f"prelude-{shape}", rep=0, phase="cold", user=make_user(), n_predict=cold_n)
        rates, state = [], "CONTINUE"
        while state == "CONTINUE" and not self.deadline.expired():
            r = self.request(srv, stage=stage, cell=f"prelude-{shape}", rep=len(rates) + 1, phase="conditioning",
                             user=make_user(), n_predict=w["cond_n_predict"])
            rates.append(r.get("prefill_tps")); state = warmup_state(rates, w["tol"], w["min"], w["max"])
        state = "UNSTABLE" if state == "CONTINUE" else state
        self.write(dict(model=srv.model["name"], stage=stage, cell=f"prelude-{shape}", phase="info", status="OK",
                        warmup=state, rates=rates))
        srv.warm[key] = state
        return state

    # ---- executor -----------------------------------------------------------------------------------------------
    def execute(self, cells):
        """Run cells in order. Past the deadline, a missing model file, a failed load or a busy GPU: NOT_RUN rows."""
        failed = {}
        busy_abort = False
        for c in cells:
            skey = json.dumps([c.spec.get("model"), c.spec.get("ngl"), c.spec.get("np"), c.spec.get("ctx_total"), c.spec.get("variant")])
            if self.stopped or self.deadline.expired():
                self.not_run(c, "DEADLINE"); continue
            if busy_abort:
                self.not_run(c, "GPU_BUSY"); continue
            if c.spec.get("skip"):
                self.not_run(c, c.spec["skip"]); continue
            if skey in failed:
                self.not_run(c, failed[skey]); continue
            m = self.models[c.model]
            if self.check_files and not os.path.exists(os.path.expanduser(m["path"])):
                failed[skey] = "MODEL_MISSING"; self.not_run(c, "MODEL_MISSING"); continue
            srv, why = self.ensure(c.spec)
            if srv is None:
                failed[skey] = why; busy_abort = busy_abort or why == "GPU_BUSY"
                self.not_run(c, why); continue
            try:
                c.fn(srv)
            except Exception as e:      # noqa: BLE001 - one broken cell must not end the run
                self.write(dict(model=c.model, stage=c.stage, cell=c.name, rep=c.rep, phase="timed", status="ERROR", error=repr(e)[:200]))

    # ---- stages -------------------------------------------------------------------------------------------------
    def stage_cfg(self, s):
        return self.cfg["stages"][s]

    def text(self, srv, tokens, scenario=None, offset=0):
        return fit_text(srv.client.count, self.corpus.pool(scenario, offset), tokens)

    def cells_P0(self):
        sc, cells = self.stage_cfg("P0"), []
        for name in sc["models"]:
            def fn(srv, name=name):
                user = self.text(srv, sc["prompt_tokens"]) + "\n\nSummarize the passage above in two sentences."
                row = self.request(srv, stage="P0", cell="smoke", rep=1, phase="cold", user=user, n_predict=sc["n_predict"], fixed_output=False,
                                   extra=dict(load_s=srv.load_s, placement=srv.placement, vram=srv.vram,
                                              token_accounting_ok=None))
                ok = row.get("evaluated_prompt_tokens") == row.get("expected_prompt_tokens") and bool(row.get("gen_tokens"))
                self.write(dict(model=name, stage="P0", cell="verdict", phase="info", status="OK" if ok and row["status"] == "OK" else "FAIL",
                                token_accounting_ok=ok, evaluated=row.get("evaluated_prompt_tokens"),
                                expected=row.get("expected_prompt_tokens"), ngl=srv.ngl, placement=srv.placement, vram=srv.vram,
                                resident=srv.placement.get("resident")))
                if srv.placement.get("resident") is not None:
                    self.state["resident"][name] = srv.placement["resident"]
                if srv.placement.get("cache_mib") and srv.model.get("family") == "qwen4":
                    self.state["cache_mib"][name] = srv.placement["cache_mib"]
                self.save_state()
            spec = dict(model=name, np=1, ctx_total=sc["ctx_total"])
            if self.models[name].get("ngl_search"):
                spec["ngl"] = self.search_ngl(name, sc)
                if spec["ngl"] is None:
                    spec["skip"] = "NO_NGL_LOADS"
            cells.append(Cell("P0", name, "smoke", 1, spec, fn))
        return cells

    def search_ngl(self, name, sc):
        """P0 for the dense offload model: bisect -ngl on load success at the context the later stages need."""
        m = self.models[name]; s = m["ngl_search"]
        if self.state["ngl"].get(name):
            return self.state["ngl"][name]
        if self.check_files and not os.path.exists(os.path.expanduser(m["path"])):
            return None

        def try_load(n):
            if self.deadline.expired():
                return False
            srv, why = self.start_server(m, n, 1, sc["search_ctx_total"])
            ok = srv is not None
            if ok:
                r = srv.client.complete("Say OK.", 1, False, 120)
                ok = not r.get("error")
            self.write(dict(model=name, stage="P0", cell="ngl-probe", phase="probe", ngl=n, status="OK" if ok else "FAIL",
                            reason=why, load_s=srv.load_s if srv else None))
            self.stop_server()
            return ok
        ngl, probes = find_max_ngl(try_load, s.get("hi", 64), m.get("ngl", 999), s.get("hint"))
        self.write(dict(model=name, stage="P0", cell="ngl-search", phase="info", status="OK" if ngl is not None else "FAIL",
                        ngl=ngl, probes=probes))
        if ngl is not None:
            self.state["ngl"][name] = ngl; self.save_state()
        return ngl

    def cells_P1(self):
        sc, cells = self.stage_cfg("P1"), []
        for name in sc["models"]:
            for c in sc["concurrency"]:
                spec = dict(model=name, np=c, ctx_total=c * sc["ctx_per_slot"])
                for w in range(1, sc["waves"] + 1):
                    cells.append(Cell("P1", name, f"c={c}/wave={w}", w, spec, lambda srv, c=c, w=w: self.p1_wave(srv, sc, c, w)))
        return cells

    def p1_wave(self, srv, sc, c, w):
        shape = f"P1-{sc['input_tokens']}"
        mk = lambda: self.text(srv, sc["input_tokens"], offset=random.randrange(1000)) + "\n\nContinue the text above with a long, detailed story."
        warm = self.prelude(srv, "P1", shape, mk, self.warm_cfg["cold_n_predict"])
        users = [self.text(srv, sc["input_tokens"], offset=10 * w + i + 1) + "\n\nContinue the text above with a long, detailed story."
                 for i in range(c)]
        cell = f"c={c}/wave={w}"
        busy0, inv0 = self.gate.foreign(srv.vram.get("host_pid") or "")
        barrier, rows = threading.Barrier(c), [None] * c

        def one(i):
            barrier.wait(30)
            rows[i] = self.request(srv, stage="P1", cell=cell, rep=w, phase="timed", user=users[i], n_predict=sc["output_tokens"],
                                   extra=dict(concurrency=c, wave=w, req_index=i, warmup=warm), inventory=False)
        with ThreadPoolExecutor(c) as ex:
            list(ex.map(one, range(c)))
        busy1, inv1 = self.gate.foreign(srv.vram.get("host_pid") or "")
        t0 = min(r["t_start"] for r in rows if r.get("t_start")); t1 = max(r["t_end"] for r in rows if r.get("t_end"))
        gen = sum(r.get("gen_tokens") or 0 for r in rows)
        win = self.tel.window(t0, t1)
        bad = [r["status"] for r in rows if r["status"] != "OK"]
        dur = t1 - t0
        out = dict(model=srv.model["name"], family=srv.model.get("family"), resident=self.is_resident(srv.model["name"]), stage="P1",
                   cell=cell, rep=w, phase="wave", status="OK" if not bad else bad[0], concurrency=c, wave=w, n_requests=c,
                   duration_s=round(dur, 3), gen_tokens=gen, agg_tps=round(gen / dur, 2) if dur > 0 else None,
                   mean_ttft_s=round(statistics.mean(r["ttft_s"] for r in rows if r.get("ttft_s")), 3) if any(r.get("ttft_s") for r in rows) else None,
                   warmup=warm, foreign_gpu_before=busy0, foreign_gpu_after=busy1, **win)
        if win.get("energy_j") is not None and gen:
            out["j_per_1k_tokens"] = round(win["energy_j"] / gen * 1000, 1)
        self.write(out)

    def cells_P4(self):
        sc, cells = self.stage_cfg("P4"), []
        for name in sc["models"]:
            spec = dict(model=name, np=1, ctx_total=sc["ctx_total"])
            for rep in range(1, sc["reps"] + 1):
                for L in sc["prompt_tokens"]:
                    cells.append(Cell("P4", name, f"prompt={L}", rep, spec, lambda srv, L=L, rep=rep: self.p4_req(srv, sc, L, rep)))
        return cells

    def p4_req(self, srv, sc, L, rep):
        mk = lambda: self.text(srv, sc["condition_tokens"], offset=random.randrange(1000)) + "\n\nContinue the text."
        warm = self.prelude(srv, "P4", f"P4-{sc['condition_tokens']}", mk, sc["output_tokens"])
        user = self.text(srv, L, offset=rep * 31 + L) + "\n\nContinue the text."
        self.request(srv, stage="P4", cell=f"prompt={L}", rep=rep, phase="timed", user=user, n_predict=sc["output_tokens"],
                     extra=dict(prompt_tokens_target=L, warmup=warm))

    def fitted_cache_mib(self, name):
        if self.state["cache_mib"].get(name):
            return self.state["cache_mib"][name]
        m = self.models[name]
        if self.deadline.expired() or (self.check_files and not os.path.exists(os.path.expanduser(m["path"]))):
            return None
        srv, _ = self.start_server(m, self.state["ngl"].get(name) or m.get("ngl", 999), 1, self.stage_cfg("P3")["ctx_total"])
        if srv and srv.placement.get("cache_mib"):
            self.state["cache_mib"][name] = srv.placement["cache_mib"]; self.save_state()
        self.stop_server()
        return self.state["cache_mib"].get(name)

    def cells_P3(self):
        sc, cells = self.stage_cfg("P3"), []
        for name in sc["models"]:
            fit = self.fitted_cache_mib(name)
            for lab, frac in sc["cache_fractions"].items():
                for mode in sc["load_modes"]:
                    spec = dict(model=name, np=1, ctx_total=sc["ctx_total"])
                    if fit:
                        spec["variant"] = dict(cache_mib=int(fit * frac), load_mode=mode)
                    else:
                        spec["skip"] = "NO_FITTED_CACHE_SIZE"
                    for rep in range(1, sc["reps"] + 1):
                        for wl in ("homogeneous", "diverse"):
                            cells.append(Cell("P3", name, f"cache={lab}/mode={mode}/work={wl}", rep, spec,
                                              lambda srv, lab=lab, mode=mode, wl=wl, rep=rep: self.p3_req(srv, sc, lab, mode, wl, rep)))
        return cells

    def p3_req(self, srv, sc, lab, mode, wl, rep):
        tail = OUT_ONE.format(topic=TOPICS[0]) if wl == "homogeneous" else OUT_ALT.format(topics=", ".join(TOPICS))
        mk = lambda: self.text(srv, sc["input_tokens"], offset=random.randrange(1000)) + "\n\n" + tail
        warm = self.prelude(srv, "P3", f"P3-{sc['input_tokens']}", mk, self.warm_cfg["cold_n_predict"])
        user = self.text(srv, sc["input_tokens"], offset=rep * 17) + "\n\n" + tail
        self.request(srv, stage="P3", cell=f"cache={lab}/mode={mode}/work={wl}", rep=rep, phase="timed", user=user,
                     n_predict=sc["output_tokens"], extra=dict(cache_label=lab, cache_mib=(srv.variant or {}).get("cache_mib"),
                                                                load_mode=mode, workload=wl, warmup=warm))

    def p5_prompt(self, doc):
        # Same layout as the 27/12 study and as corpus/gen.build_prompt: instructions, questions,
        # the text, then the questions again. The question type is never shown to the model.
        qtext = "\n".join(f"{q['id']}. {q['question']}" for q in doc["questions"])
        return (f"{doc.get('instructions', '')}\n\nQuestions:\n{qtext}\n\n--- TEXT START ---\n{doc['text']}"
                f"\n--- TEXT END ---\n\nQuestions again:\n{qtext}\n")

    def cells_P5(self):
        sc, cells = self.stage_cfg("P5"), []
        docs = self.pick_p5_docs(sc["docs"])
        for name in sc["models"]:
            spec = dict(model=name, np=1, ctx_total=sc["ctx_total"])
            for i in range(sc["docs"]):
                d = docs[i] if i < len(docs) else None
                s = dict(spec, skip="NO_CORPUS_DOC") if d is None or not self.scorer else spec
                if d is not None and not self.scorer:
                    s["skip"] = "NO_SCORER"
                cells.append(Cell("P5", name, f"doc={d['doc_id'] if d else i + 1}", 1, s, lambda srv, d=d: self.p5_req(srv, sc, d)))
        return cells

    def pick_p5_docs(self, n):
        ids = self.stage_cfg("P5").get("doc_ids")
        if ids:  # explicit, preregistered documents (pilot plan: 4 scenario-B documents)
            got = {d.get("doc_id"): d for d in self.corpus.docs}
            chosen = [got[i] for i in ids if i in got][:n]
            if len(chosen) == n:
                return chosen   # otherwise (another corpus) fall back to the round-robin choice below
        by, picked = {}, []
        for d in self.corpus.docs:
            by.setdefault(d.get("scenario"), []).append(d)
        while len(picked) < n and any(by.values()):
            for s in sorted(by):
                if by[s] and len(picked) < n:
                    picked.append(by[s].pop(0))
        return picked

    def p5_req(self, srv, sc, d):
        row = self.request(srv, stage="P5", cell=f"doc={d['doc_id']}", rep=1, phase="timed", user=self.p5_prompt(d), n_predict=sc["n_predict"],
                           fixed_output=False, extra=dict(doc_id=d["doc_id"], scenario=d.get("scenario"), warmup="skipped (accuracy stage)"))
        content = row.get("_content") or ""
        mk = srv.model.get("hidden_marker")
        answer = content.split(mk, 1)[1] if mk and mk in content else content
        sc_res = self.scorer(answer, d["questions"]) if row["status"] in ("OK", "TRUNCATED") or content else {}
        valid = sc_res.get("format", "NONE") != "NONE" and sc_res.get("schema_ok", False)
        status = row["status"] if row["status"] != "OK" else ("OK" if valid else "INVALID_FORMAT")
        corr, tot = sc_res.get("correct"), sc_res.get("total")
        extra = dict(model=srv.model["name"], family=srv.model.get("family"), resident=self.is_resident(srv.model["name"]), stage="P5",
                     cell=f"doc={d['doc_id']}", rep=1, phase="score", doc_id=d["doc_id"], scenario=d.get("scenario"), status=status,
                     correct=corr, total=tot, frac=round(corr / tot, 4) if corr is not None and tot else None,
                     format=sc_res.get("format"), schema_ok=sc_res.get("schema_ok"), per_question=sc_res.get("per_question"),
                     answer_head=answer[:200])
        if row.get("energy_j") and corr:
            extra["j_per_correct"] = round(row["energy_j"] / corr, 1)
        self.write(extra)
        os.makedirs(os.path.join(self.dir, "answers"), exist_ok=True)
        with open(os.path.join(self.dir, "answers", f"{srv.model['name']}-{d['doc_id']}.txt"), "w") as f:
            f.write(content)

    def cells_P2(self):
        sc, cells = self.stage_cfg("P2"), []
        for name in sc["models"]:
            spec = dict(model=name, np=1, ctx_total=sc["ctx_total"])
            for si, seed in enumerate(sc["seeds"]):
                for inp, scen in (("homogeneous", "A"), ("diverse", "D")):
                    docs = self.corpus.scenario(scen)
                    d = docs[si] if si < len(docs) else None
                    for out in ("one-topic", "alternating"):
                        s = dict(spec, skip="NO_CORPUS_DOC") if d is None else spec
                        cells.append(Cell("P2", name, f"seed={seed}/in={inp}/out={out}", seed, s,
                                          lambda srv, d=d, inp=inp, out=out, seed=seed: self.p2_req(srv, sc, d, inp, out, seed)))
        return cells

    def p2_req(self, srv, sc, d, inp, out, seed):
        tail = OUT_ONE.format(topic=TOPICS[0]) if out == "one-topic" else OUT_ALT.format(topics=", ".join(TOPICS))
        body = fit_text(srv.client.count, d["text"] + "\n\n" + self.corpus.pool(d.get("scenario")), sc["input_tokens"])
        mk = lambda: body + "\n\n" + tail
        warm = self.prelude(srv, "P2", f"P2-{sc['input_tokens']}", mk, self.warm_cfg["cold_n_predict"])
        self.request(srv, stage="P2", cell=f"seed={seed}/in={inp}/out={out}", rep=seed, phase="timed", user=mk(), n_predict=sc["output_tokens"],
                     extra=dict(seed=seed, input_pattern=inp, output_pattern=out, doc_id=d["doc_id"], warmup=warm))

    # ---- main ---------------------------------------------------------------------------------------------------
    def run(self, stages):
        for s in stages:
            if self.stopped:
                break
            self.log(f"== {s} (remaining {max(0, self.deadline.remaining() / 60):.1f} min)")
            cells = getattr(self, f"cells_{s}")()
            self.execute(cells)
        self.stop_server()


def manifest(args, cfg, run_dir, image, extra):
    def sh(c):
        try: return subprocess.run(c, capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.TimeoutExpired): return ""
    m = dict(args=vars(args), config=cfg, python=sys.version.split()[0], image=image,
             llama_commit=sh(["docker", "run", "--rm", "--entrypoint", "cat", image, "/LLAMA_COMMIT"]),
             gpu=sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader"]),
             started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra)
    json.dump(m, open(os.path.join(run_dir, "manifest.json"), "w"), indent=1, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None); ap.add_argument("--stages", default=os.environ.get("PILOT_STAGES", ""))
    ap.add_argument("--max-min", type=float, default=float(os.environ.get("PILOT_MAX_MIN", 120)))
    ap.add_argument("--deadline-epoch", type=float, default=None)
    ap.add_argument("--corpus-dir", default=os.path.expanduser("~/qwen4-bench/corpus"))
    ap.add_argument("--models-dir", default=None); ap.add_argument("--mem-cap", default=os.environ.get("MEM_CAP", ""))
    args = ap.parse_args(argv)
    cfg = json.load(open(args.config))
    os.makedirs(os.path.join(args.run_dir, "answers"), exist_ok=True)
    run_id = args.run_id or os.path.basename(args.run_dir.rstrip("/"))
    stages = [s for s in (args.stages.replace(",", " ").split() or cfg.get("stage_order", STAGE_ORDER)) if s in STAGE_ORDER]
    image = f"qwen4-llamacpp:{cfg.get('image_tag', 'b13729')}"
    cmds = open(os.path.join(args.run_dir, "commands.txt"), "a")
    launcher = DockerLauncher(image, f"qwen4-srv-{run_id}", run_id, os.path.expanduser(args.models_dir or cfg["models_dir"]),
                              cfg["blobs_dir"], args.mem_cap, cfg.get("port", 18099), lambda c: (cmds.write(c + "\n"), cmds.flush()))
    help_text = subprocess.run(["docker", "run", "--rm", "--gpus", "all", image, "--help"], capture_output=True, text=True).stdout
    tel = Telemetry(args.run_dir); tel.start()
    corpus = Corpus(args.corpus_dir)
    p = Pilot(cfg, args.run_dir, run_id, Deadline(args.max_min, args.deadline_epoch), launcher, Gate(), tel, corpus,
              load_scorer(args.corpus_dir), help_text=help_text or None)
    manifest(args, cfg, args.run_dir, image, dict(stages=stages, corpus_docs=[d["doc_id"] for d in corpus.docs], scorer=bool(p.scorer)))
    signal.signal(signal.SIGTERM, lambda *_: setattr(p, "stopped", True))
    try:
        p.run(stages)
    finally:
        p.stop_server(); tel.stop()
    p.log(f"PILOT END: {args.run_dir}")


if __name__ == "__main__":
    main()
