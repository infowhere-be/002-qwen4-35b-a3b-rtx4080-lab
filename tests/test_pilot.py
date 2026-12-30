"""Pilot harness against a mocked llama-server, mocked nvidia-smi and a fake launcher. Nothing touches a GPU or a server."""
import copy
import json
import os
import subprocess
import threading
import time

import pytest

import pilot
import pilot_report
from mock_llama import MockLlama, MARKER
from test_wrapper import env_for, bench_args

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "pilot.json")))


class FakeLauncher:
    def __init__(self, ngl_max=999):
        self.up, self.starts, self.ngl_max = False, [], ngl_max

    def start(self, model_path, flags):
        ngl = int(flags[flags.index("-ngl") + 1])
        self.starts.append((model_path, flags))
        if ngl > self.ngl_max:
            raise subprocess.CalledProcessError(1, "docker")
        self.up = True

    def alive(self): return self.up
    def logs(self): return "load_tensors: offloaded 41/41 layers to GPU\nllama: --moe-cache-mib 6000\n"
    def host_pid(self): return "123"
    def stop(self): self.up = False


class FakeGate:
    def foreign(self, own=""): return False, ""
    def inventory(self): return ""
    def vram_by_pid(self): return {"123": 9000}


def tiny_cfg():
    c = copy.deepcopy(CFG)
    c["stages"]["P0"].update(prompt_tokens=20, n_predict=6, ctx_total=512, search_ctx_total=1024)
    c["stages"]["P1"].update(input_tokens=30, output_tokens=6, ctx_per_slot=128, concurrency=[1, 2])
    c["stages"]["P4"].update(prompt_tokens=[10, 20], output_tokens=3, condition_tokens=20, ctx_total=128)
    c["stages"]["P3"].update(input_tokens=20, output_tokens=5, ctx_total=256)
    c["stages"]["P5"].update(target_tokens=40, n_predict=30, ctx_total=512)
    c["stages"]["P2"].update(input_tokens=40, output_tokens=6, ctx_total=512)
    c["warmup"].update(cold_n_predict=3, cond_n_predict=2)
    return c


def write_corpus(tmp_path):
    out = tmp_path / "corpus" / "out"; out.mkdir(parents=True)
    for i, sc in enumerate("AABBCCDD"):
        d = dict(doc_id=f"doc{i}", scenario=sc, seed=i, domain_order=[sc], text=" ".join(f"{sc}{i}x{j}" for j in range(200)),
                 questions=[{"id": "Q1", "type": "t", "question": "q1?", "gold": "a", "gold_kind": "str"},
                            {"id": "Q2", "type": "t", "question": "q2?", "gold": "b", "gold_kind": "str"}], instructions="Answer in JSON.")
        (out / f"doc{i}.json").write_text(json.dumps(d))
    return str(tmp_path / "corpus")


def fake_score(answer, questions):
    return {"format": "STRICT", "schema_ok": True, "correct": len(questions) - 1, "total": len(questions), "per_question": {}}


@pytest.fixture
def mock():
    m = MockLlama(); yield m; m.close()


def make_pilot(tmp_path, mock, cfg=None, max_min=120, now=time.time, launcher=None, corpus=True, scorer=fake_score):
    cfg = cfg or tiny_cfg()
    run = tmp_path / "run"; run.mkdir(exist_ok=True)
    cdir = write_corpus(tmp_path) if corpus else None
    return pilot.Pilot(cfg, str(run), "pilot-test", pilot.Deadline(max_min, now=now), launcher or FakeLauncher(), FakeGate(),
                       pilot.NullTelemetry(), pilot.Corpus(cdir), scorer, port=mock.port, sleep=lambda s: None, check_files=False)


def rows_of(p):
    return [json.loads(l) for l in open(os.path.join(p.dir, "pilot.jsonl"))]


# ---- pure rules -----------------------------------------------------------------------------------------------------
def test_nonce_unique_and_first_line():
    prompts = [pilot.with_nonce("same body")[1] for _ in range(500)]
    firsts = [p.split("\n", 1)[0] for p in prompts]
    assert len(set(firsts)) == 500 and all(f.startswith("[request id ") for f in firsts)


def test_warmup_stop_rule():
    assert pilot.warmup_state([100]) == "CONTINUE"
    assert pilot.warmup_state([100, 104]) == "STABLE"                       # 4 % <= 5 %
    assert pilot.warmup_state([100, 106]) == "CONTINUE"                     # 6 %
    assert pilot.warmup_state([100, 120, 140, 170]) == "CONTINUE"
    assert pilot.warmup_state([100, 120, 140, 170, 200]) == "UNSTABLE"      # cap of 5
    assert pilot.warmup_state([100, 120, 140, 150, 152]) == "STABLE"        # settles on the last allowed one
    assert pilot.warmup_state([None, 100]) == "CONTINUE"


def test_energy_integration():
    flat = [(t, 100.0) for t in range(0, 11)]
    assert pilot.integrate_energy(flat, 2, 7) == pytest.approx(500)
    ramp = [(0, 0.0), (10, 100.0)]                                          # 10 W/s: integral over [0,10] = 500 J
    assert pilot.integrate_energy(ramp, 0, 10) == pytest.approx(500)
    assert pilot.integrate_energy(ramp, 2.5, 3.5) == pytest.approx(30)      # window inside one sample interval
    assert pilot.integrate_energy(flat, 5, 20) is None                      # not covered
    assert pilot.integrate_energy([], 0, 1) is None


def test_telemetry_window_parses_files(tmp_path):
    t0 = int(time.time()) - 20
    fmt = lambda t: time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(t))
    (tmp_path / "telemetry-gpu.csv").write_text("".join(f"{fmt(t0 + i)}.000, 200.0, 80, 9000, 2100, 10000, 60\n" for i in range(15)))
    (tmp_path / "telemetry-pcie.txt").write_text("# Time gpu rx tx\n" + "".join(
        f"{time.strftime('%H:%M:%S', time.localtime(t0 + i))} 0 500 20\n" for i in range(15)))
    tel = pilot.Telemetry(str(tmp_path)); tel.procs = [object()]
    w = tel.window(t0 + 2, t0 + 8)
    assert w["energy_j"] == pytest.approx(1200, rel=1e-3) and w["power_mean_w"] == 200.0 and w["mem_max_mib"] == 9000
    assert w["pcie_rx_mean_mbs"] == 500 and w["pcie_rx_mb"] == pytest.approx(500 * 7, abs=500)


def test_energy_integration_ignores_duplicated_and_unsorted_samples():
    flat = [(t, 100.0) for t in range(0, 11)]
    dup = flat[:6] + flat[3:] + flat[:4]                                    # what two racing readers appended
    assert pilot.integrate_energy(dup, 2, 7) == pytest.approx(500)


def test_telemetry_concurrent_windows_read_each_sample_once(tmp_path):
    """Eight request threads ask for their windows at the same time (stage T1C): no sample may be appended twice."""
    t0 = int(time.time()) - 30
    fmt = lambda t: time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(t))
    (tmp_path / "telemetry-gpu.csv").write_text("".join(f"{fmt(t0 + i)}.000, 200.0, 80, 9000, 2100, 10000, 60\n" for i in range(25)))
    (tmp_path / "telemetry-pcie.txt").write_text("# Time gpu rx tx\n")
    tel = pilot.Telemetry(str(tmp_path)); tel.procs = [object()]
    real_read, gate = tel._read, threading.Barrier(8)

    def slow_read(*a):                                                      # widen the race window deterministically
        try: gate.wait(timeout=0.5)
        except threading.BrokenBarrierError: pass
        return real_read(*a)
    tel._read = slow_read
    out = [None] * 8
    ths = [threading.Thread(target=lambda i=i: out.__setitem__(i, tel.window(t0 + 2, t0 + 21))) for i in range(8)]
    [t.start() for t in ths]; [t.join() for t in ths]
    assert len(tel.gpu) == 25
    assert all(w["gpu_samples"] == 20 and w["energy_j"] == pytest.approx(200 * 19, rel=1e-3) for w in out)


def test_p0_binary_search_on_ngl():
    for threshold in (0, 1, 37, 63, 64):
        calls = []
        got, probes = pilot.find_max_ngl(lambda n: calls.append(n) or n <= threshold, hi=64, first=999, hint=44)
        assert got == threshold and len(probes) <= 9
    got, probes = pilot.find_max_ngl(lambda n: True, hi=64)
    assert got == 999 and len(probes) == 1
    assert pilot.find_max_ngl(lambda n: False, hi=64)[0] is None


def test_flags_build_and_validate():
    q = next(m for m in CFG["models"] if m["name"] == "qwen4-iq4")
    f = pilot.build_flags(q, 999, 2, 6144, 18099, dict(cache_mib=3000, load_mode="none"))
    assert f[f.index("-np") + 1] == "2" and f.count("--load-mode") == 1 and f[f.index("--load-mode") + 1] == "none"
    assert f[f.index("--moe-cache-mib") + 1] == "3000" and "--moe-cache-fit" in f and "-cmoe" in f
    help_text = open(os.path.join(ROOT, "results/runs/20261227T171811Z/flags.txt")).read() + "\n-fit,  --fit [on|off]                   whether to adjust unset arguments to fit in device memory\n"
    for m in CFG["models"]:
        assert pilot.validate_flags(m["flags"], help_text) == [], m["name"]
    assert pilot.validate_flags(["--no-such-flag"], help_text) == ["--no-such-flag"]


def test_parse_placement():
    p = pilot.parse_placement("offloaded 33/65 layers to GPU\nmoe cache: size 5120.0 MiB")
    assert p["offloaded"] == [33, 65] and p["resident"] is False and p["cache_mib"] == 5120.0
    assert pilot.parse_placement("offloaded 41/41 layers to GPU")["resident"] is True


# ---- against the mock server ----------------------------------------------------------------------------------------
def test_hidden_tokens_are_counted_and_charged(tmp_path):
    m = MockLlama(hidden=3, tok_delay=0.01)      # slow enough that wall_s (rounded to ms) is exact to 5 %
    try:
        c = pilot.Llama(f"http://127.0.0.1:{m.port}", pilot.SAMPLING, {}, MARKER)
        r = c.complete("hello world", 10, True, 30)
        assert r["gen_tokens"] == 10 and r["hidden_tokens"] == 4 and r["visible_tokens"] == 6 and r["hidden_marker_seen"]
        assert r["visible_tps_wall"] == pytest.approx(6 / r["wall_s"], rel=0.05)
    finally:
        m.close()


def test_concurrent_wave_overlaps_and_aggregates(tmp_path):
    m = MockLlama(tok_delay=0.03)
    try:
        p = make_pilot(tmp_path, m)
        p.execute([c for c in p.cells_P1() if c.model == "qwen4-iq4" and c.name.startswith("c=2")])
        rows = rows_of(p)
        waves = [r for r in rows if r["phase"] == "wave"]
        assert len(waves) == 2 and m.max_active == 2
        for w in waves:
            assert w["n_requests"] == 2 and w["gen_tokens"] == 12 and w["status"] == "OK"
            assert w["agg_tps"] == pytest.approx(w["gen_tokens"] / w["duration_s"], rel=0.01)
            reqs = [r for r in rows if r["phase"] == "timed" and r["cell"] == w["cell"]]
            assert len(reqs) == 2 and max(r["t_start"] for r in reqs) < min(r["t_end"] for r in reqs)   # really overlapped
        assert any(r["phase"] == "cold" for r in rows) and any(r["phase"] == "conditioning" for r in rows)
        assert len(m.requests) == len({r["prompt"] for r in m.requests})
        firsts = [r["prompt"].split("\n", 1)[0] for r in m.requests]
        assert len(set(firsts)) == len(firsts) and all(r["cache_prompt"] is False for r in m.requests)
    finally:
        m.close()


def test_conditioning_runs_until_two_agree(tmp_path):
    m = MockLlama(prefill_rates=[500, 1000, 1300, 1310])        # cold, then conditioning: 1000, 1300 (no), 1310 (yes)
    try:
        p = make_pilot(tmp_path, m)
        p.execute([c for c in p.cells_P4() if c.model == "qwen4-iq4" and c.rep == 1][:1])
        rows = rows_of(p)
        assert [r["phase"] for r in rows if r["phase"] in ("cold", "conditioning")] == ["cold", "conditioning", "conditioning", "conditioning"]
        assert next(r for r in rows if r["phase"] == "info")["warmup"] == "STABLE"
        assert [r["warmup"] for r in rows if r["phase"] == "timed"] == ["STABLE"]
    finally:
        m.close()


def test_unstable_flagged_after_five(tmp_path):
    m = MockLlama(prefill_rates=[100, 100, 200, 300, 450, 700, 1000])
    try:
        p = make_pilot(tmp_path, m)
        p.execute([c for c in p.cells_P4() if c.model == "qwen4-iq4"][:1])
        rows = rows_of(p)
        assert sum(r["phase"] == "conditioning" for r in rows) == 5
        assert next(r for r in rows if r["phase"] == "info")["warmup"] == "UNSTABLE"
    finally:
        m.close()


def test_deadline_records_not_run_and_sends_nothing_after(tmp_path):
    clock = {"t": 1000.0}
    m = MockLlama()
    try:
        p = make_pilot(tmp_path, m, max_min=25, now=lambda: clock["t"])
        seen = []
        spec = dict(model="gemma4", np=1, ctx_total=256)

        def fn(srv, i):
            seen.append(i); clock["t"] += 600; srv.client.complete("x y", 2, True, 10)
        cells = [pilot.Cell("P4", "gemma4", f"cell{i}", 1, spec, lambda srv, i=i: fn(srv, i)) for i in range(5)]
        p.execute(cells)
        rows = rows_of(p)
        assert seen == [0, 1, 2] and len(m.requests) == 3
        nr = [r for r in rows if r["status"] == "NOT_RUN"]
        assert [r["cell"] for r in nr] == ["cell3", "cell4"] and all(r["reason"] == "DEADLINE" for r in nr)
    finally:
        m.close()


def test_expired_deadline_whole_run_is_not_run(tmp_path):
    m = MockLlama()
    try:
        p = make_pilot(tmp_path, m, max_min=0)
        p.run(["P0", "P1", "P4", "P3", "P5", "P2"])
        rows = rows_of(p)
        assert m.requests == [] and rows and all(r["status"] in ("NOT_RUN", "FAIL") for r in rows)
        assert {r["stage"] for r in rows if r["status"] == "NOT_RUN"} == {"P0", "P1", "P4", "P3", "P5", "P2"}
    finally:
        m.close()


def test_p0_search_finds_largest_ngl_that_loads(tmp_path):
    m = MockLlama()
    try:
        p = make_pilot(tmp_path, m, launcher=FakeLauncher(ngl_max=37))
        p.execute(p.cells_P0())
        rows = rows_of(p)
        assert p.state["ngl"]["qwen3-32b-q4"] == 37
        s = next(r for r in rows if r["cell"] == "ngl-search")
        assert s["ngl"] == 37 and len(s["probes"]) <= 9
        v = next(r for r in rows if r["cell"] == "verdict" and r["model"] == "qwen3-32b-q4")
        assert v["ngl"] == 37                                                  # recorded with the found -ngl
    finally:
        m.close()


def test_full_pilot_end_to_end_and_report(tmp_path):
    m = MockLlama(answer=lambda prompt: '{"Q1":"a","Q2":"b"}')
    try:
        p = make_pilot(tmp_path, m)
        p.run(["P0", "P1", "P4", "P3", "P5", "P2"])
        rows = rows_of(p)
        by_stage = {s: [r for r in rows if r["stage"] == s] for s in "P0 P1 P4 P3 P5 P2".split()}
        assert all(by_stage.values())
        assert not [r for r in rows if r["status"] == "NOT_RUN"], [r for r in rows if r["status"] == "NOT_RUN"][:3]
        assert len([r for r in by_stage["P1"] if r["phase"] == "wave"]) == 5 * 2 * 2
        assert len([r for r in by_stage["P4"] if r["phase"] == "timed"]) == 5 * 2 * 2
        assert len([r for r in by_stage["P3"] if r["phase"] == "timed"]) == 16
        assert len([r for r in by_stage["P5"] if r["phase"] == "score"]) == 20
        assert len([r for r in by_stage["P2"] if r["phase"] == "timed"]) == 24
        assert p.state["cache_mib"]["qwen4-iq4"] == 6000.0 and p.state["resident"]["gemma4"] is True
        p3 = {r["cache_mib"] for r in by_stage["P3"] if r["phase"] == "timed"}
        assert p3 == {6000, 3000}
        out = pilot_report.render(pilot_report.load_rows(os.path.join(p.dir, "pilot.jsonl")))
        for s in ("P0", "P1", "P4", "P3", "P5", "P2"):
            assert f"| {pilot_report.DECIDERS[['P0','P1','P4','P3','P5','P2'].index(s)][1]} |" in out
    finally:
        m.close()


def test_missing_model_and_unsupported_flag_are_not_run(tmp_path, mock):
    p = make_pilot(tmp_path, mock)
    p.check_files = True
    p.execute([pilot.Cell("P4", "gemma4", "x", 1, dict(model="gemma4", np=1, ctx_total=128), lambda s: None)])
    p.check_files = False; p.help_text = "-fa,   --flash-attn [on|off|auto]"
    p.models["gemma4"]["flags"] = ["-fa", "on", "--bogus"]
    p.execute([pilot.Cell("P4", "gemma4", "y", 1, dict(model="gemma4", np=1, ctx_total=128), lambda s: None)])
    assert [r["reason"] for r in rows_of(p)] == ["MODEL_MISSING", "FLAG_UNSUPPORTED:--bogus"]


def test_busy_gpu_aborts_without_loading(tmp_path, mock):
    class Busy(FakeGate):
        def foreign(self, own=""): return True, "4242, python3, 5000"
    p = make_pilot(tmp_path, mock)
    p.gate = Busy(); p.timeouts["wait_gpu_s"] = 30
    p.execute([pilot.Cell("P4", "gemma4", f"c{i}", 1, dict(model="gemma4", np=1, ctx_total=128), lambda s: None) for i in range(3)])
    assert [r["reason"] for r in rows_of(p)] == ["GPU_BUSY"] * 3 and p.launcher.starts == []


def mock_nvsmi(tmp_path, body):
    b = tmp_path / "bin"; b.mkdir(exist_ok=True)
    f = b / "nvidia-smi"; f.write_text("#!/usr/bin/env bash\n" + body + "\n"); f.chmod(0o755)
    return dict(os.environ, PATH=f"{b}:{os.environ['PATH']}")


def test_real_gate_with_mocked_nvidia_smi(tmp_path, monkeypatch):
    g = pilot.Gate(os.path.join(ROOT, "remote", "gpu_inventory.sh"))
    monkeypatch.setenv("PATH", mock_nvsmi(tmp_path, "exit 0")["PATH"])
    assert g.foreign("")[0] is False
    monkeypatch.setenv("PATH", mock_nvsmi(tmp_path, 'echo "4242, python3, 5130"')["PATH"])
    busy, d = g.foreign("")
    assert busy and "4242" in d and g.vram_by_pid() == {"4242": 5130}
    monkeypatch.setenv("PATH", mock_nvsmi(tmp_path, "echo boom >&2; exit 9")["PATH"])
    assert g.foreign("")[0] is True                                          # fail-closed


def test_fit_text_hits_target_without_sending_the_whole_corpus():
    sizes = []
    count = lambda t: sizes.append(len(t)) or len(t.split())
    t = pilot.fit_text(count, " ".join(f"w{i}" for i in range(100000)), 500)
    assert 490 <= len(t.split()) <= 500 and max(sizes) < 20000


# ---- scripts and wrapper --------------------------------------------------------------------------------------------
def test_scripts_parse():
    for f in ("remote/pilot.sh", "qwen4-lab.sh"):
        assert subprocess.run(["bash", "-n", os.path.join(ROOT, f)]).returncode == 0


def test_wrapper_pilot_option(tmp_path):
    r = subprocess.run(["bash", os.path.join(ROOT, "qwen4-lab.sh"), "pilot"], env=env_for(tmp_path, PILOT_MAX_MIN="90", PILOT_STAGES="P0 P1", DEADLINE="06:00"),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    a = bench_args(tmp_path)
    assert a[0].startswith("pilot-") and a[1] == "qwen4-bench" and a[2] == "0" and a[4] == "06:00" and a[5] == "90" and a[6] == "P0 P1"
