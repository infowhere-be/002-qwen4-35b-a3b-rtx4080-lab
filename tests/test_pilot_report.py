"""Decision rules of pilot_report.py on synthetic pilot.jsonl rows."""
import json

import pilot_report as R


def wave(model, fam, res, c, w, tps):
    return dict(stage="P1", phase="wave", status="OK", model=model, family=fam, resident=res, concurrency=c, wave=w, agg_tps=tps)


def p1(q4, res):          # q4/res: {(c, wave): tps}
    return [wave("qwen4", "qwen4", False, c, w, v) for (c, w), v in q4.items()] + \
           [wave("dense", "qwen3", True, c, w, v) for (c, w), v in res.items()]


def grid(f):
    return {(c, w): f(c) for c in (1, 2, 4) for w in (1, 2)}


def test_p1_crossover_in_both_waves_triggers():
    rows = p1(grid(lambda c: 100), grid(lambda c: 120))
    assert R.decide_P1(rows)[0] == R.TRIG


def test_p1_crossover_in_one_wave_only_does_not_trigger():
    res = grid(lambda c: 100); res[(2, 1)] = 130
    assert R.decide_P1(p1(grid(lambda c: 100), res))[0] == R.NOT


def test_p1_degradation_ratio_triggers():
    q4 = grid(lambda c: {1: 100, 2: 90, 4: 60}[c])           # Qwen4 loses scaling
    res = grid(lambda c: {1: 100, 2: 150, 4: 300}[c]) ; res = {k: v / 3 for k, v in res.items()}
    d = R.decide_P1(p1(q4, {k: {1: 100, 2: 100, 4: 100}[k[0]] for k in q4}))
    assert d[0] == R.TRIG and "R4/R1" in d[1]                # R4=0.6, R1=1.0 -> 0.6 <= 0.75


def test_p1_insufficient_and_not_triggered():
    assert R.decide_P1([])[0] == R.INS
    assert R.decide_P1(p1(grid(lambda c: 100), {k: 100 for k in grid(lambda c: 0)}))[0] == R.NOT


def p4(model, fam, res, cell, rep, ttft, wall):
    return dict(stage="P4", phase="timed", status="OK", model=model, family=fam, resident=res, cell=cell, rep=rep, ttft_s=ttft, wall_s=wall)


def test_p4_rules():
    rows = [p4("q", "qwen4", False, "prompt=128", r, 1.0, 2.0) for r in (1, 2)] + [p4("g", "gemma", True, "prompt=128", r, 0.8, 1.9) for r in (1, 2)]
    assert R.decide_P4(rows)[0] == R.TRIG                    # 1.0/0.8 = 1.25 in both reps
    rows[3] = p4("g", "gemma", True, "prompt=128", 2, 0.99, 1.9)
    assert R.decide_P4(rows)[0] == R.NOT                     # only one rep
    assert R.decide_P4(rows[:2])[0] == R.INS


def p3(cl, mode, wl, rep, tps):
    return dict(stage="P3", phase="timed", status="OK", cache_label=cl, load_mode=mode, workload=wl, rep=rep, decode_tps=tps, pcie_rx_mean_mbs=100)


def test_p3_rules():
    def build(f):
        return [p3(cl, mo, wl, rep, f(cl, mo, wl, rep)) for cl in ("fit", "half") for mo in ("mmap", "none") for wl in ("homogeneous", "diverse") for rep in (1, 2)]
    assert R.decide_P3(build(lambda cl, mo, wl, rep: 30.0))[0] == R.NOT
    assert R.decide_P3(build(lambda cl, mo, wl, rep: 30.0 * (1.2 if cl == "fit" else 1)))[0] == R.TRIG
    assert R.decide_P3(build(lambda cl, mo, wl, rep: 30.0 * (1.2 if (cl == "fit" and rep == 1) else 1)))[0] == R.NOT
    assert R.decide_P3(build(lambda cl, mo, wl, rep: 30.0 * (1.18 if mo == "mmap" else 1)))[0] == R.TRIG
    assert R.decide_P3([])[0] == R.INS


def p5(model, fam, doc, frac, status="OK"):
    return dict(stage="P5", phase="score", model=model, family=fam, doc_id=doc, frac=frac, status=status)


def test_p5_rules():
    docs = ["a", "b", "c", "d"]
    q = [p5("q", "qwen4", d, 0.9) for d in docs]
    assert R.decide_P5(q + [p5("g", "gemma", d, 0.9) for d in docs])[0] == R.NOT
    assert R.decide_P5(q + [p5("g", "gemma", d, 0.8) for d in docs])[0] == R.TRIG          # 10 points
    assert R.decide_P5(q + [p5("g", "gemma", d, 0.0, "INVALID_FORMAT") for d in docs])[0] == R.TRIG
    assert R.decide_P5(q)[0] == R.INS


def p2(model, seed, inp, out, pre, dec):
    return dict(stage="P2", phase="timed", status="OK", model=model, seed=seed, input_pattern=inp, output_pattern=out, prefill_tps=pre, decode_tps=dec)


def test_p2_rules():
    def build(f):
        return [p2("q", s, i, o, 1000, f(s, i, o)) for s in (1, 2) for i in ("homogeneous", "diverse") for o in ("one-topic", "alternating")]
    assert R.decide_P2(build(lambda s, i, o: 30.0))[0] == R.NOT
    assert R.decide_P2(build(lambda s, i, o: 30.0 * (1.15 if o == "one-topic" else 1)))[0] == R.TRIG
    assert R.decide_P2(build(lambda s, i, o: 30.0 * (1.15 if (o == "one-topic" and s == 1) else 1)))[0] == R.NOT
    assert R.decide_P2([])[0] == R.INS


def test_report_renders_every_stage(tmp_path):
    f = tmp_path / "pilot.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in p1(grid(lambda c: 100), grid(lambda c: 100))) + "\n")
    assert R.main(["x", str(tmp_path)]) == 0
    text = (tmp_path / "PILOT_REPORT.md").read_text()
    for name in ("P0", "P1", "P4", "P3", "P5", "P2"):
        assert name in text
    assert "NOT TRIGGERED" in text and "INSUFFICIENT DATA" in text
