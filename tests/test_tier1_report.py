"""tier1_report.py on synthetic rows: CI calculation, seed clustering, valid attempts, crossover winners, statuses."""
import random

import pytest

import tier1_report as R


def score(model, scen, size, seed, frac, status="OK", attempt=1, **kw):
    cid = f"T1A|{model}|{scen}-{size}-s{seed}"
    return dict(stage="T1A", phase="score", model=model, scenario=scen, size=size, seed=seed, frac=frac, status=status, cell_id=cid, attempt=attempt, **kw)


def done(model, scen, size, seed, attempt=1, terminal=True, status="OK"):
    return dict(phase="cell_done", cell_id=f"T1A|{model}|{scen}-{size}-s{seed}", attempt=attempt, terminal=terminal, status=status, stage="T1A", model=model)


def synthetic(diff_by_seed, base=0.6, scenarios="ABCDE", sizes=("8k",), model="m", ref="qwen4-iq4", reps=1):
    rows = []
    for seed, d in diff_by_seed.items():
        for scen in scenarios:
            for size in sizes:
                for m, v in ((ref, base), (model, base + d)):
                    rows += [score(m, scen, size, seed, v), done(m, scen, size, seed)]
    return rows


def test_bootstrap_ci_covers_the_mean_and_is_reproducible():
    vals = [4, 6, 5, 7, 3, 5]
    m, lo, hi = R.bootstrap_ci(vals)
    assert m == pytest.approx(5) and lo < m < hi and (lo, hi) == R.bootstrap_ci(vals)[1:]
    assert 3 <= lo and hi <= 7
    assert R.bootstrap_ci([5]) == (5, None, None) and R.bootstrap_ci([]) == (None, None, None)
    m0, lo0, hi0 = R.bootstrap_ci([0.0] * 6)
    assert (m0, lo0, hi0) == (0, 0, 0)


def test_ci_on_known_data_excludes_zero_for_a_consistent_gap_and_includes_it_for_noise():
    data = synthetic({s: 0.10 for s in range(1001, 1007)})                      # +10 points in every seed
    d = R.decide_accuracy(R.accuracy_scores(R.valid_rows(data)[0])[0])["m"]["8k"]
    assert d["mean"] == pytest.approx(10) and d["lo"] == pytest.approx(10) and d["verdict"] == "difference"
    noisy = synthetic(dict(zip(range(1001, 1007), (0.08, -0.07, 0.05, -0.06, 0.02, -0.02))))
    d = R.decide_accuracy(R.accuracy_scores(R.valid_rows(noisy)[0])[0])["m"]["8k"]
    assert d["lo"] < 0 < d["hi"] and d["verdict"].startswith("inconclusive")
    assert len(d["per_seed"]) == 6


def test_the_seed_is_the_cluster_more_cells_per_seed_do_not_tighten_the_interval():
    diffs = dict(zip(range(1001, 1007), (0.08, -0.07, 0.05, -0.06, 0.02, -0.02)))
    one = R.decide_accuracy(R.accuracy_scores(R.valid_rows(synthetic(diffs, scenarios="A"))[0])[0])["m"]["8k"]
    many = R.decide_accuracy(R.accuracy_scores(R.valid_rows(synthetic(diffs, scenarios="ABCDE", sizes=("8k",)))[0])[0])["m"]["8k"]
    assert (one["lo"], one["hi"]) == pytest.approx((many["lo"], many["hi"]))


def test_only_the_cells_both_models_have_are_paired():
    rows = synthetic({1001: 0.1, 1002: 0.1})
    rows += [score("m", "A", "8k", 1003, 0.0), done("m", "A", "8k", 1003)]          # m has a seed the reference lacks
    per = R.paired_by_seed(R.accuracy_scores(R.valid_rows(rows)[0])[0], "m", "qwen4-iq4")
    assert set(per) == {1001, 1002}


def test_a_yielded_or_superseded_attempt_is_not_data():
    rows = [score("m", "A", "8k", 1001, 0.1, attempt=1), score("m", "A", "8k", 1001, 0.9, attempt=2),
            dict(phase="cell_done", cell_id="T1A|m|A-8k-s1001", attempt=2, terminal=True, status="OK", stage="T1A", model="m"),
            score("m", "B", "8k", 1001, 0.5, attempt=1)]                               # no cell_done: cut off, not data
    data, cells = R.valid_rows(rows)
    assert [r["frac"] for r in data] == [0.9] and list(cells) == ["T1A|m|A-8k-s1001"]
    later = rows + [dict(phase="cell_done", cell_id="T1A|m|A-8k-s1001", attempt=3, terminal=False, status="GPU_BUSY", stage="T1A", model="m")]
    assert [r["frac"] for r in R.valid_rows(later)[0]] == [0.9]                       # a terminal attempt wins over a later non-terminal one


def test_na_and_invalid_cells_are_counted_apart():
    rows = []
    for seed, (st, f) in enumerate((("OK", 0.9), ("INVALID_FORMAT", 0.4), ("NA_CONTEXT", None), ("EMPTY_OUTPUT", None)), 1001):
        rows += [score("m", "A", "8k", seed, f, status=st), done("m", "A", "8k", seed, status=st)]
    scores, status = R.accuracy_scores(rows)
    assert len(scores) == 2 and status[("m", "8k")]["NA_CONTEXT"] == 1 and status[("m", "8k")]["EMPTY_OUTPUT"] == 1
    txt = R.render(rows + [])
    assert "(2, 1)" in txt                                                              # n scored = 2, NA = 1


def test_crossover_map_names_the_winner_per_condition_and_flags_inversions():
    rows = []
    for model, tps, ttft, ej in (("qwen4-iq4", 100, 0.5, 1000), ("gemma4", 190, 0.05, 400)):
        for rep in range(3):
            cid = f"T1B|{model}|in128|out32|r{rep}"
            rows += [dict(stage="T1B", phase="timed", model=model, status="OK", input_tokens_target=128, output_tokens_target=32, gen_tokens=32,
                          wall_s=32 / tps, ttft_s=ttft, j_per_1k_tokens=ej, cell_id=cid, attempt=1),
                     dict(phase="cell_done", cell_id=cid, attempt=1, terminal=True, status="OK", stage="T1B", model=model)]
        for c in (1, 4):
            cid = f"T1C|{model}|c{c}|homogeneous|w1"
            rows += [dict(stage="T1C", phase="wave", model=model, status="OK", concurrency=c, mix="homogeneous", agg_tps=tps * c * (1 if model == "gemma4" else 0.5),
                          mean_ttft_s=ttft, duration_s=4, j_per_1k_tokens=ej, cell_id=cid, attempt=1),
                     dict(phase="cell_done", cell_id=cid, attempt=1, terminal=True, status="OK", stage="T1C", model=model)]
    txt = R.render(rows)
    assert "### T1B short requests" in txt and "### T1C concurrency" in txt
    line = next(l for l in txt.splitlines() if l.startswith("| in 128 / out 32 |"))
    assert "**gemma4**" in line and "x ref" in line and "1.90x" in line                  # throughput advantage 190/100
    assert line.count("**gemma4**") == 4 and " - " in line or "| - |" in line            # 4 metrics won; accuracy has no value
    assert R.winner_cell({"qwen4-iq4": 5, "x": 3}, True, "qwen4-iq4").endswith("(ref)")
    assert "**x**" in R.winner_cell({"qwen4-iq4": 5, "x": 3}, False, "qwen4-iq4")        # lower is better


def test_render_with_no_rows_does_not_crash_and_statuses_use_the_state():
    txt = R.render([], dict(battery_id="b", planned={"T1A": 10}, done={"T1A|m|x": {}}))
    assert "No accuracy cells finished yet." in txt and "| T1A | 10 | 1 | 9 |" in txt


def test_main_writes_the_report(tmp_path):
    d = tmp_path / "run"; d.mkdir()
    import json
    (d / "tier1.jsonl").write_text("\n".join(json.dumps(r) for r in synthetic({1001: 0.1, 1002: 0.2})) + "\nnot json\n")
    out = tmp_path / "out"
    assert R.main([str(d), "--out", str(out)]) == 0
    assert "Paired difference against qwen4-iq4" in (out / "TIER1_REPORT.md").read_text()


def test_accuracy_uses_the_exact_count_not_the_rounded_fraction():
    """frac is stored with 4 decimals (23/24 -> 0.9583); averaging it printed 93.7 where 23,22,24,22 of 24 is exactly 93.75 -> 93.8."""
    rows = []
    for seed, c in zip(range(1001, 1005), (23, 22, 24, 21)):
        rows += [score("qwen4-iq4", "A", "32k", seed, round(c / 24, 4), correct=c, total=24), done("qwen4-iq4", "A", "32k", seed)]
    scores, _ = R.accuracy_scores(rows)
    assert scores[("qwen4-iq4", "A", "32k", 1001)] == 23 / 24
    assert "| qwen4-iq4 | 93.8 (4, 0) |" in R.render(rows)
