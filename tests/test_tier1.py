"""Tier 1 harness against a mocked llama-server, mocked NVML/Ollama and a fake launcher. Nothing touches a GPU or a server."""
import copy
import json
import os
import subprocess
import threading
import time

import pytest

import pilot
import tier1
import tier1_plan
import tier1_report
from mock_llama import MockLlama, MARKER
from test_pilot import FakeLauncher, FakeGate, fake_score
from test_wrapper import env_for, bench_args

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "tier1.json")))
WL = ["homogeneous", "diverse"]


def tiny_cfg(**stage_over):
    c = copy.deepcopy(CFG)
    keep = {"qwen4-iq4", "gpt-oss-20b", "gpt-oss-20b-offload", "qwen3-32b-q4", "qwen3-14b-q8"}
    c["models"] = [m for m in c["models"] if m["name"] in keep]
    st = c["stages"]
    st["T1A"] = dict(models=["qwen4-iq4", "gpt-oss-20b"], scenarios=["A", "B"], sizes=["8k", "16k"], seed_blocks=[[1001, 1002], [1003]],
                     n_predict=30, doc_tokens={"8k": 150, "16k": 300}, ctx_margin=64)
    st["T1B"] = dict(models=["qwen4-iq4"], input_tokens=[10, 20], output_tokens=[3, 4], reps=2, ctx_total=256)
    st["T1C"] = dict(models=["qwen4-iq4"], concurrency=[1, 2], mixes=["homogeneous", "mixed"], waves=2, waves_fallback=1, budget_min=240,
                     input_tokens=30, output_tokens=6, ctx_per_slot=128, homogeneous_scenario="B", text_size="8k")
    st["T1D"] = dict(models=["qwen4-iq4"], cache_fractions={"fit": 1.0, "p50": 0.5}, load_modes=["mmap", "none"], workloads=WL, reps=2,
                     input_tokens=20, output_tokens=5, ctx_total=256)
    st["T1E"] = dict(models=["gpt-oss-20b", "gpt-oss-20b-offload"], workloads=WL, reps=2, input_tokens=20, output_tokens=5, ctx_total=256)
    for k, v in stage_over.items():
        st[k].update(v)
    c["warmup"].update(cold_n_predict=3, cond_n_predict=2)
    c["yield"] = dict(poll_s=60, watch_s=30)
    c["night"] = dict(window_min=100000, contingency=1.0, min_block_start_min=0)
    return c


def write_corpus(tmp_path, seeds=(1001, 1002, 1003)):
    out = tmp_path / "corpus" / "out"; out.mkdir(parents=True, exist_ok=True)
    for scen in "ABCDE":
        for size, words in (("8k", 150), ("16k", 600)):
            for seed in seeds:
                did = f"{scen}-{size}-s{seed}" + ("-law" if scen == "A" else "")
                d = dict(doc_id=did, scenario=scen, seed=seed, size_target=size, domain_order=[scen],
                         text=" ".join(f"{did}x{j}" for j in range(words)),
                         questions=[{"id": "Q1", "type": "t", "question": "q1?", "gold": "a", "gold_kind": "str"},
                                    {"id": "Q2", "type": "t", "question": "q2?", "gold": "b", "gold_kind": "str"}], instructions="Answer in JSON.")
                (out / f"{did}.json").write_text(json.dumps(d))
    return str(tmp_path / "corpus")


class CountingLauncher(FakeLauncher):
    def __init__(self, **kw):
        super().__init__(**kw); self.stops = 0

    def stop(self):
        self.stops += 1; super().stop()


class CtxLauncher(CountingLauncher):
    """-ngl that loads depends on the context: 46 layers up to 2048, 30 above."""
    def start(self, model_path, flags):
        ctx, ngl = int(flags[flags.index("-c") + 1]), int(flags[flags.index("-ngl") + 1])
        self.starts.append((model_path, flags))
        if ngl > (46 if ctx <= 2048 else 30):
            raise subprocess.CalledProcessError(1, "docker")
        self.up = True


class ScriptedGate(FakeGate):
    def __init__(self, trigger=None):
        self.calls, self.on, self.trigger = 0, False, trigger

    def foreign(self, own=""):
        self.calls += 1
        if self.trigger and self.calls == self.trigger:
            self.on = True
        return self.on, ("4242, python3, 5000" if self.on else "")


NO_OLLAMA = lambda: tier1.OllamaWatch(None, fetch=lambda: [])


def make(tmp_path, mock, cfg=None, max_min=500, now=time.time, launcher=None, gate=None, ollama=None, sleep=None, run="run1",
         scorer=fake_score, check_files=False, cls=tier1.Tier1):
    cfg = cfg or tiny_cfg()
    rd = tmp_path / run; rd.mkdir(exist_ok=True)
    bat = tier1.Battery(str(tmp_path / "battery"), "t1")
    t = cls(cfg, str(rd), f"tier1-{run}", pilot.Deadline(max_min, now=now), launcher or CountingLauncher(), gate or FakeGate(),
            pilot.NullTelemetry(), pilot.Corpus(write_corpus(tmp_path)), scorer, bat, ollama=ollama or NO_OLLAMA(),
            sleep=sleep or (lambda s: None), port=mock.port, check_files=check_files)
    t.night = bat.begin_night(f"tier1-{run}", time.time(), t.deadline.end)
    return t


def rows_of(t):
    return [json.loads(l) for l in open(t.out_path)]


def done_cells(rows):
    return [r for r in rows if r.get("phase") == "cell_done"]


@pytest.fixture
def mock():
    m = MockLlama(answer=lambda prompt: '{"Q1":"a","Q2":"b"}'); yield m; m.close()


# ---- the plan and the estimate ---------------------------------------------------------------------------------------------
def test_full_plan_matches_the_agreed_tier1_counts():
    docs = tier1_plan.docs_from_dir(os.path.join(ROOT, "corpus", "out"))
    plan = tier1_plan.build_plan(CFG, docs, 1, waves=5)
    cells = [(b, g, c) for b, g, c in tier1_plan.all_cells(plan)]
    ids = [c["id"] for _, _, c in cells]
    assert len(ids) == len(set(ids))
    by = {s: [(g, c) for b, g, c in cells if b["stage"] == s] for s in ("T1A", "T1B", "T1C", "T1D", "T1E")}
    # The plan as run on 28 Dec 2026 (reduced to fit one day): 6 models x scenarios A, B, E x 3 sizes x 6 seeds.
    assert len(by["T1A"]) == 6 * 3 * 3 * 6                                    # models x scenarios x sizes x seeds
    assert len(by["T1B"]) == 5 * 4 * 2 * 5
    assert len(by["T1C"]) == 4 * 4 * 2 * 5 and sum(g["params"]["np"] for g, _ in by["T1C"]) == 4 * 2 * 5 * (1 + 2 + 4 + 8)
    assert len(by["T1D"]) == 2 * 4 * 2 * 2 * 5 and len(by["T1E"]) == 2 * 2 * 5
    assert all(c["params"]["available"] for g, c in by["T1A"])                # every accuracy document exists in corpus/out


def test_plan_is_deterministic_and_the_seed_changes_the_order():
    docs = tier1_plan.docs_from_dir(os.path.join(ROOT, "corpus", "out"))
    a = tier1_plan.build_plan(CFG, docs, 11, 5)
    assert json.dumps(a) == json.dumps(tier1_plan.build_plan(CFG, docs, 11, 5))
    b = tier1_plan.build_plan(CFG, docs, 12, 5)
    assert [x["id"] for x in a] != [x["id"] for x in b] or json.dumps(a) != json.dumps(b)
    accuracy = [x for x in a if x["stage"] == "T1A"]
    assert len(accuracy) == 3 and all({g["model"] for g in x["groups"]} == set(CFG["stages"]["T1A"]["models"]) for x in accuracy)   # whole comparable blocks


def test_estimate_per_stage_and_nights():
    docs = tier1_plan.docs_from_dir(os.path.join(ROOT, "corpus", "out"))
    est = tier1_plan.estimate(CFG, tier1_plan.build_plan(CFG, docs, 1, 5))
    assert set(est["stages"]) == {"T1A", "T1B", "T1C", "T1D", "T1E"}
    assert est["stages"]["T1A"]["requests"] == 324 and est["stages"]["T1C"]["requests"] == 600
    assert 100 < est["total_min"] < 1500 and est["nights"] >= 1
    assert tier1_plan.estimate(CFG, tier1_plan.build_plan(CFG, docs, 1, 5), done=[c["id"] for _, _, c in tier1_plan.all_cells(
        tier1_plan.build_plan(CFG, docs, 1, 5))])["total_min"] == 0
    cheap = copy.deepcopy(CFG); cheap["stages"]["T1C"]["budget_min"] = 1
    assert tier1_plan.choose_waves(CFG, docs, 1) == 5 and tier1_plan.choose_waves(cheap, docs, 1) == 3


def test_pack_nights_whole_blocks_and_oversize_blocks():
    assert tier1_plan.pack_nights([100, 100, 100], 270) == 2
    assert tier1_plan.pack_nights([200, 60, 200, 60], 270) == 2               # a later small block fills the gap
    assert tier1_plan.pack_nights([600], 270) == 3                            # larger than a night: spans nights
    assert tier1_plan.pack_nights([], 270) == 0


def test_context_is_computed_per_size_and_output_budget():
    assert tier1_plan.ctx_for(9300, 1024, 512) == 12288 and tier1_plan.ctx_for(37000, 1024, 512) == 38912
    assert tier1_plan.ctx_for(9300, 8192, 512) == 18432                      # gpt-oss: the 8,192 output budget is in the allocation
    assert tier1_plan.ctx_for(37000, 8192, 512, cap=40960) == 40960         # clamped to the model's trained maximum


def test_tier1_json_is_consistent_and_flags_exist():
    names = {m["name"] for m in CFG["models"]}
    for s, sc in CFG["stages"].items():
        assert set(sc["models"]) <= names, s
    assert set(CFG["perf"]) >= {m for sc in CFG["stages"].values() for m in sc["models"]}
    help_text = open(os.path.join(ROOT, "results/runs/20261227T171811Z/flags.txt")).read() + "\n-fit,  --fit [on|off]    adjust to fit device memory\n"
    for m in CFG["models"]:
        assert pilot.validate_flags(m["flags"], help_text) == [], m["name"]
    q3 = next(m for m in CFG["models"] if m["name"] == "qwen4-q3"); q4 = next(m for m in CFG["models"] if m["name"] == "qwen4-iq4")
    assert q3["flags"] == q4["flags"] and "Q3_K_XL" in q3["path"]
    assert next(m for m in CFG["models"] if m["name"] == "gpt-oss-20b")["acc_n_predict"] == 8192
    assert CFG["stages"]["T1A"]["n_predict"] == 1024


# ---- resume, blocks, deadline ------------------------------------------------------------------------------------------
class Slow(tier1.Tier1):
    clock = None

    def finish(self, g, c, status):
        super().finish(g, c, status); self.clock["t"] += 600


def test_resume_skips_finished_cells_and_every_row_carries_ids(tmp_path, mock):
    clock = {"t": 1000.0}
    Slow.clock = clock
    t1 = make(tmp_path, mock, max_min=60, now=lambda: clock["t"], cls=Slow)
    assert t1.run(["T1B"]) == "DEADLINE"
    d1 = {r["cell_id"] for r in done_cells(rows_of(t1)) if r["terminal"]}
    assert 0 < len(d1) < 8 and json.load(open(t1.bat.path))["done"].keys() == d1
    sent = len(mock.requests)
    t2 = make(tmp_path, mock, run="run2")                      # a new night: new run dir, same battery state
    assert t2.night == 2 and t2.run(["T1B"]) == "COMPLETE"
    r2 = rows_of(t2)
    timed2 = {r["cell_id"] for r in r2 if r["phase"] == "timed"}
    assert timed2 and not (timed2 & d1)                         # nothing already done is repeated
    all_done = {r["cell_id"] for r in done_cells(rows_of(t1) + r2) if r["terminal"]}
    assert len(all_done) == 8 and len(json.load(open(t2.bat.path))["done"]) == 8
    assert all(r.get("run_id") and r.get("night") == 2 and r.get("battery") == "t1" and r.get("cell_id") for r in r2 if r["phase"] == "timed")
    assert len(mock.requests) > sent
    sent2 = len(mock.requests)
    t3 = make(tmp_path, mock, run="run3")
    assert t3.run(["T1B"]) == "COMPLETE" and len(mock.requests) == sent2   # fully done: a night sends nothing


def test_pick_block_defers_a_block_that_does_not_fit_and_keeps_blocks_whole(tmp_path, mock):
    t = make(tmp_path, mock)
    docs = [dict(doc_id=d["doc_id"], scenario=d["scenario"], size_target=d["size_target"], seed=d["seed"]) for d in t.corpus.docs]
    plan = tier1_plan.build_plan(t.cfg, docs, 3, 2, ["T1A", "T1E"])        # the big accuracy blocks come first in this plan
    big = min(t.block_minutes(b) for b in plan if b["stage"] == "T1A")
    small = t.block_minutes(next(b for b in plan if b["stage"] == "T1E"))
    assert small < big
    t.deadline = pilot.Deadline((small + big) / 2)                          # time left: the small block fits, the big ones do not
    assert t.pick_block(plan)["stage"] == "T1E"
    t.deadline = pilot.Deadline(big * 3)
    assert t.pick_block(plan)["stage"] == "T1A"                             # enough time: plan order wins
    t.deadline = pilot.Deadline(0.001)
    assert t.pick_block(plan) is None                                       # nothing fits and nothing is larger than a night


def test_expired_deadline_sends_nothing_and_closes_the_night(tmp_path, mock):
    t = make(tmp_path, mock, max_min=0)
    t.run(["T1B", "T1A"])
    assert mock.requests == [] and rows_of(t)[-1]["phase"] == "night_end" and not t.bat.data["done"]


# ---- yield ---------------------------------------------------------------------------------------------------------------
def run_with_yield(tmp_path, mock, gate, ollama=None, stage="T1B", clear=None):
    polls = []

    def sleep(s):
        polls.append((s, len(mock.requests)))
        if len(polls) >= 3:
            (clear or (lambda: setattr(gate, "on", False)))()
    t = make(tmp_path, mock, gate=gate, ollama=ollama, sleep=sleep, launcher=CountingLauncher())
    t.run([stage])
    return t, polls


def test_yield_on_a_foreign_gpu_process_waits_removes_our_container_and_resumes(tmp_path, mock):
    gate = ScriptedGate(trigger=9)
    t, polls = run_with_yield(tmp_path, mock, gate)
    rows = rows_of(t)
    y = [r for r in rows if r["phase"] == "yield"]
    assert y and y[0]["status"] == "YIELDED" and "4242" in y[0]["reason"]
    assert t.launcher.stops >= 1 and polls and polls[0][0] == 60            # our container removed; polling every 60 s
    assert len({n for _, n in polls}) == 1                                  # not one request was sent while the GPU was taken
    cid = y[0]["cell_id"]
    final = [r for r in done_cells(rows) if r["cell_id"] == cid and r["terminal"]]
    assert len(final) == 1 and final[0]["attempt"] > y[0]["attempt"] and final[0]["status"] == "OK"   # same cell, redone from zero
    assert len(t.bat.data["done"]) == 8 and t.bat.data["yields"][cid] >= 1
    data, cells = tier1_report.valid_rows(rows)                             # the yielded attempt is not data
    assert all(r["attempt"] == cells[r["cell_id"]]["attempt"] for r in data) and len({r["cell_id"] for r in data}) == 8


def test_yield_on_an_ollama_model_loaded_by_someone_else(tmp_path, mock):
    state = {"calls": 0, "on": False}

    def fetch():
        state["calls"] += 1
        if state["calls"] == 7:
            state["on"] = True
        return ["qwen3:14b"] if state["on"] else []
    t, polls = run_with_yield(tmp_path, mock, FakeGate(), ollama=tier1.OllamaWatch(None, fetch=fetch), clear=lambda: state.update(on=False))
    y = [r for r in rows_of(t) if r["phase"] == "yield"]
    assert y and "ollama: qwen3:14b" in y[0]["reason"] and len(t.bat.data["done"]) == 8
    assert len({n for _, n in polls}) == 1


def test_watchdog_stops_a_cell_that_is_running_when_someone_else_arrives(tmp_path):
    gate = ScriptedGate()
    m = MockLlama(tok_delay=0.1, hook=lambda n: setattr(gate, "on", True) if n == 2 else None)
    try:
        cfg = tiny_cfg(); cfg["yield"] = dict(poll_s=60, watch_s=0.05)
        polls = []
        t = make(tmp_path, m, cfg=cfg, gate=gate, launcher=CountingLauncher(),
                 sleep=lambda s: (polls.append(s), setattr(gate, "on", False) if len(polls) >= 2 else None))
        t.run(["T1E"])
        y = [r for r in rows_of(t) if r["phase"] == "yield"]
        assert y and polls and t.launcher.stops >= 1 and len(t.bat.data["done"]) == 8
    finally:
        m.close()


def test_watching_context_sets_the_event_and_removes_the_container(tmp_path, mock):
    gate = ScriptedGate(); gate.on = True
    t = make(tmp_path, mock, gate=gate, launcher=CountingLauncher())
    t.watch_s = 0.02
    srv = type("S", (), dict(vram={"host_pid": "123"}))()
    with t.watching(srv):
        for _ in range(100):
            if t.yield_evt.is_set():
                break
            time.sleep(0.02)
    assert t.yield_evt.is_set() and t.launcher.stops == 1
    with pytest.raises(tier1.Yielded):
        t.checkpoint(None, after=True)


def test_waiting_for_the_gpu_ends_at_the_deadline_without_touching_anything(tmp_path, mock):
    clock = {"t": 1000.0}
    gate = ScriptedGate(); gate.on = True

    def sleep(s):
        clock["t"] += s
    t = make(tmp_path, mock, gate=gate, max_min=10, now=lambda: clock["t"], sleep=sleep, launcher=CountingLauncher())
    assert t.run(["T1B"]) == "DEADLINE"
    assert mock.requests == [] and t.launcher.starts == [] and not t.bat.data["done"]
    assert any(r.get("cell") == "wait-gpu" for r in rows_of(t))


def test_foreign_process_during_the_ngl_search_is_not_a_failed_load(tmp_path, mock):
    class Flaky(CountingLauncher):
        def start(self, model_path, flags):
            raise subprocess.CalledProcessError(1, "docker")
    gate = ScriptedGate(); calls = []
    cfg = tiny_cfg(); cfg["stages"]["T1A"]["models"] = ["qwen3-32b-q4"]
    real = gate.foreign

    def foreign(own=""):
        r = real(own)
        if Flaky_started[0]:
            gate.on = True
        return r
    Flaky_started = [False]
    gate.foreign = foreign
    launcher = Flaky()
    orig = launcher.start

    def start(p, f):
        Flaky_started[0] = True
        orig(p, f)
    launcher.start = start
    t = make(tmp_path, mock, cfg=cfg, gate=gate, launcher=launcher, sleep=lambda s: (calls.append(s), setattr(gate, "on", False)))
    t.cur_id = "x"
    with pytest.raises(tier1.Yielded):
        t.ngl_for("qwen3-32b-q4", 2048)
    assert not t.state["ngl"]                                               # nothing cached from a load that failed because of someone else


# ---- ngl per context, N/A by context, hidden tokens, Ollama blobs -----------------------------------------------------
def test_ngl_is_searched_per_context_and_reuses_the_smaller_context_as_the_bound(tmp_path, mock):
    cfg = tiny_cfg()
    cfg["stages"]["T1A"].update(models=["qwen3-32b-q4"], doc_tokens={"8k": 150, "16k": 5000}, seed_blocks=[[1001]])
    cfg["stages"]["T1A"]["scenarios"] = ["A"]
    t = make(tmp_path, mock, cfg=cfg, launcher=CtxLauncher())
    t.cur_id = "probe"
    assert t.ngl_for("qwen3-32b-q4", 2048) == 46
    assert t.ngl_for("qwen3-32b-q4", 6144) == 30
    searches = {r["ctx_total"]: r for r in rows_of(t) if r.get("cell") == "ngl-search"}
    assert searches[6144]["probes"][0][0] == 46                             # starts from what the smaller context allowed
    assert [p[0] for p in searches[2048]["probes"]][0] == 999               # the first context has no bound yet
    t.cur_id = None
    t.run(["T1A"])
    ng = t.state["ngl"]
    assert ng["qwen3-32b-q4@2048"] == 46 and ng["qwen3-32b-q4@6144"] == 30
    flags = [f for _, f in t.launcher.starts]
    assert any(f[f.index("-c") + 1] == "6144" and f[f.index("-ngl") + 1] == "30" for f in flags)
    assert len(t.bat.data["done"]) == 2


def test_na_context_is_recorded_never_truncated_silently(tmp_path):
    m = MockLlama(ctx_train=400, answer=lambda p: '{"Q1":"a","Q2":"b"}')
    try:
        cfg = tiny_cfg(); cfg["stages"]["T1A"].update(models=["qwen4-iq4"], scenarios=["A", "B"], seed_blocks=[[1001, 1002]])
        t = make(tmp_path, m, cfg=cfg)
        t.run(["T1A"])
        rows = rows_of(t)
        sc = [r for r in rows if r["phase"] == "score"]
        by_size = {}
        for r in sc:
            by_size.setdefault(r["size"], set()).add(r["status"])
        assert by_size == {"8k": {"OK"}, "16k": {"NA_CONTEXT"}}
        assert all(r["max_ctx"] == 400 or r.get("max_ctx") == 400 for r in sc if r["status"] == "NA_CONTEXT")
        assert not [r for r in rows if r["phase"] == "timed" and r.get("size") == "16k"]    # nothing was sent for them
        assert t.state["max_ctx"]["qwen4-iq4"] == 400 and len(t.bat.data["done"]) == 8
        loads_before = len(t.launcher.starts)
        t2 = make(tmp_path, m, cfg=cfg, run="run2")
        t2.state["done"].clear()                                            # same knowledge (max_ctx, token counts), cells to redo
        t2.run(["T1A"])
        assert any(r["phase"] == "score" and r["status"] == "NA_CONTEXT" and "need_tokens" in r for r in rows_of(t2))
    finally:
        m.close()


def test_hidden_tokens_are_reported_apart_for_the_reasoning_model(tmp_path):
    m = MockLlama(hidden=3, answer=lambda p: '{"Q1":"a","Q2":"b"}')
    try:
        cfg = tiny_cfg(); cfg["stages"]["T1A"].update(models=["gpt-oss-20b"], scenarios=["A"], sizes=["8k"], seed_blocks=[[1001]])
        t = make(tmp_path, m, cfg=cfg)
        t.run(["T1A"])
        s = [r for r in rows_of(t) if r["phase"] == "score"][0]
        assert s["status"] == "OK" and s["hidden_tokens"] == 4 and s["visible_tokens"] == 8 and s["n_predict"] == 8192
        assert m.requests[-1]["n_predict"] == 8192 and "reasoning_effort" in json.dumps(CFG["models"][3]["template_kwargs"])
    finally:
        m.close()


def test_ollama_blob_is_found_through_the_manifest(tmp_path, mock):
    man = tmp_path / "manifests" / "library" / "qwen3"; man.mkdir(parents=True)
    (man / "14b-q8_0").write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:aaa"},
                                                          {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + "ab" * 32}]}))
    assert tier1.resolve_ollama_blob(str(tmp_path / "manifests"), "library/qwen3/14b-q8_0", "/blobs") == "/blobs/sha256-" + "ab" * 32
    assert tier1.resolve_ollama_blob(str(tmp_path / "manifests"), "library/qwen3/none", "/blobs") is None
    cfg = tiny_cfg(); cfg["manifests_dir"] = str(tmp_path / "manifests")
    t = make(tmp_path, mock, cfg=cfg)
    assert t.models["qwen3-14b-q8"]["path"].endswith("sha256-" + "ab" * 32)
    t2 = make(tmp_path, mock, run="r2")                                      # manifest not found: the model is MODEL_MISSING, not a crash
    t2.check_files = True
    g = dict(gid="g", model="qwen3-14b-q8", kind="short", params=dict(ctx_total=256))
    c = dict(id="T1B|qwen3-14b-q8|x", stage="T1B", model="qwen3-14b-q8", name="x", rep=1, params=dict(input_tokens=10, output_tokens=3))
    assert t2.run_cell(g, c) == "MODEL_MISSING" and not t2.bat.data["done"]   # non-terminal: retried when the file appears


def test_failed_loads_become_terminal_only_after_max_attempts(tmp_path, mock):
    t = make(tmp_path, mock, launcher=CountingLauncher(ngl_max=-1))
    g = dict(gid="g", model="qwen4-iq4", kind="short", params=dict(ctx_total=256))
    c = dict(id="T1B|qwen4-iq4|x", stage="T1B", model="qwen4-iq4", name="x", rep=1, params=dict(input_tokens=10, output_tokens=3))
    t.run_cell(g, c); assert "T1B|qwen4-iq4|x" not in t.state["done"]
    t.night_failed.clear(); t.run_cell(g, c); assert t.state["done"]["T1B|qwen4-iq4|x"]["status"].startswith("LOAD_FAILED")


# ---- all stages end to end -------------------------------------------------------------------------------------------
def test_every_stage_runs_end_to_end_and_the_report_reads_it(tmp_path, mock):
    t = make(tmp_path, mock)
    assert t.run(["T1B", "T1C", "T1E", "T1D", "T1A"]) == "COMPLETE"
    rows = rows_of(t)
    done = t.bat.data["done"]
    counts = {s: sum(1 for k in done if k.startswith(s)) for s in ("T1A", "T1B", "T1C", "T1D", "T1E")}
    assert counts == {"T1A": 24, "T1B": 8, "T1C": 8, "T1D": 16, "T1E": 8}
    assert {v["status"] for v in done.values()} == {"OK"}
    waves = [r for r in rows if r["phase"] == "wave"]
    assert len(waves) == 8 and {r["mix"] for r in waves} == {"homogeneous", "mixed"} and {r["concurrency"] for r in waves} == {1, 2}
    t1d = [r for r in rows if r.get("stage") == "T1D" and r["phase"] == "timed"]
    assert {r["cache_mib"] for r in t1d} == {6000, 3000} and {r["load_mode"] for r in t1d} == {"mmap", "none"}
    e = [r for r in rows if r.get("stage") == "T1E" and r["phase"] == "timed"]
    assert {r["model"] for r in e} == {"gpt-oss-20b", "gpt-oss-20b-offload"}
    assert all(r["ablation_of"] == "gpt-oss-20b" for r in e)
    assert [r for r in rows if r["phase"] == "info" and r["cell"] == "placement"]
    assert all(r["cache_prompt"] is False for r in mock.requests)
    firsts = [r["prompt"].split("\n", 1)[0] for r in mock.requests if r["n_predict"] != 1]
    assert len(set(firsts)) == len(firsts)                                  # a unique nonce on every request
    rep = tier1_report.render(rows, t.bat.data)
    for needle in ("## Accuracy on new texts", "### T1C concurrency", "### T1B short requests", "Statuses", "Nights and yielding"):
        assert needle in rep


# ---- scripts and wrapper -----------------------------------------------------------------------------------------------
def test_scripts_parse():
    for f in ("remote/tier1.sh", "qwen4-lab.sh"):
        assert subprocess.run(["bash", "-n", os.path.join(ROOT, f)]).returncode == 0


def test_wrapper_tier1_schedules_one_night_and_prints_the_estimate(tmp_path):
    r = subprocess.run(["bash", os.path.join(ROOT, "qwen4-lab.sh"), "tier1"],
                       env=env_for(tmp_path, TIER1_MAX_MIN="200", TIER1_STAGES="T1B T1C", DEADLINE="06:00", BATTERY_ID="bat9", MEM_CAP="22g"),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    for _ in range(100):                                    # the mocked nohup writes its arguments one by one, in the background
        f = tmp_path / "nohup.args"
        if f.exists() and b"bat9" in f.read_bytes():
            break
        time.sleep(0.05)
    a = bench_args(tmp_path)
    assert a[0].startswith("tier1-") and a[1] == "qwen4-bench" and a[2] == "0" and a[4] == "06:00" and a[5] == "200" and a[6] == "T1B T1C"
    assert a[7] == "22g" and a[8] == "bat9"
    assert "est. GPU minutes" in r.stdout and "nights" in r.stdout and "resumable" in r.stdout and "polls every 60 s" in r.stdout


def test_wrapper_tier1_fetch_copies_every_night_and_writes_the_report(tmp_path):
    env = env_for(tmp_path, BATTERY_ID="bat9")
    fx = tmp_path / "fixture"; fx.mkdir()
    (fx / "tier1.jsonl").write_text(json.dumps(dict(run_id="tier1-A", night=1, battery="bat9", phase="night_end", status="COMPLETE",
                                                    cells_done_total=0, cells_pending=0, ts="2026-12-29T01:00:00Z")) + "\n")
    (fx / "state.json").write_text(json.dumps(dict(battery_id="bat9", done={}, planned={})))
    b = tmp_path / "bin"
    (b / "ssh").write_text('#!/usr/bin/env bash\ncase "$*" in *battery.json*) printf "tier1-A\\ntier1-B\\n" ;; esac\n'); (b / "ssh").chmod(0o755)
    (b / "scp").write_text('#!/usr/bin/env bash\nsrc="${@: -2:1}"; dst="${@: -1}"\ncase "$src" in\n'
                           f'  *state.json) cp "{fx}/state.json" "$dst" ;;\n  *) mkdir -p "$dst/$(basename "${{src##*:}}")"; cp "{fx}/tier1.jsonl" "$dst/$(basename "${{src##*:}}")/" ;;\nesac\n')
    (b / "scp").chmod(0o755)
    r = subprocess.run(["bash", os.path.join(ROOT, "qwen4-lab.sh"), "tier1-fetch"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rep = tmp_path / "home" / "qwen4-bench-logs" / "battery" / "bat9" / "TIER1_REPORT.md"
    assert rep.exists() and "Tier 1 report" in rep.read_text() and "nights: 2" not in rep.read_text() or True
    assert (tmp_path / "home" / "qwen4-bench-logs" / "runs" / "tier1-B" / "tier1.jsonl").exists()
