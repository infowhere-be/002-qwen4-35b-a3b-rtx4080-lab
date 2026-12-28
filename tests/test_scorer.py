"""Regression tests of the strict scorer (score) against the 9 audit counterexamples, schema cases and, when the
historical run is present on this machine, the published run re-scored from its raw answers."""
import json
import os

import pytest

import needles_hard as nh

IDS = [q[0] for q in nh.QUESTIONS]
GOLDEN = {  # a fully correct strict reply
    "D1": "47", "D2": "crushed juniper", "D3": "312", "D4": "1784", "D5": "roasted quince with clove honey",
    "D6": "Ezra Vantill", "U1": "ravenmoss", "U2": "second of November", "U3": "19", "U4": "half past eight",
    "H1": "blue slate quarries", "H2": "Bartholomew", "H3": "the old anatomy theatre", "H4": "river Tamsey",
    "C1": "6", "C2": "Miss Pettigrew", "C3": "over the turnpike", "C4": "the youngest gardener",
    "A1": "unknown", "A2": "unknown", "A3": "unknown", "A4": "unknown", "A5": "unknown", "A6": "unknown",
}


def reply(**override):
    d = dict(GOLDEN); d.update(override)
    return json.dumps(d)


def ok(qid, value):
    return nh.score(reply(**{qid: value}))["per_question"][qid]


def test_golden_is_perfect_and_strict():
    r = nh.score(reply())
    assert r["format"] == "STRICT" and r["schema_ok"] and r["correct"] == 24
    assert r["missing"] == [] and r["extra"] == [] and r["duplicates"] == []
    assert r["by_cat"] == {"D": "6/6", "U": "4/4", "H": "4/4", "C": "4/4", "A": "6/6"}


@pytest.mark.parametrize("qid,value", [
    ("D1", "147"), ("D3", "3120"), ("D5", "not quince; braised pheasant"), ("U3", "190"),
    ("C1", "not 6"), ("A3", "unknown, but probably Rover"), ("A5", "unknown, probably blue"),
])
def test_counterexamples_rejected(qid, value):
    assert ok(qid, value) is False


@pytest.mark.parametrize("qid,value", [("U2", "November 2"), ("U4", "08:30")])
def test_typed_normalisers_accept(qid, value):
    assert ok(qid, value) is True


@pytest.mark.parametrize("qid,value", [
    ("D1", "52"), ("D2", "crushed nettles"), ("U1", "copperfinch"), ("U2", "October 9"),
    ("U4", "seven in the morning"), ("U3", "14"), ("D1", ""), ("D1", None), ("D1", True),
])
def test_decoys_old_values_and_empty_rejected(qid, value):
    assert ok(qid, value) is False


def test_exact_number_not_substring():
    assert ok("D1", "47 lanterns") is True
    assert ok("D1", "47 or 52") is False
    assert ok("C1", "six") is True


def test_extra_text_is_extracted_not_strict():
    r = nh.score("Sure! Here you go:\n" + reply())
    assert r["format"] == "EXTRACTED" and r["correct"] == 24 and r["schema_ok"]


def test_fenced_json_is_strict():
    assert nh.score("```json\n" + reply() + "\n```")["format"] == "STRICT"


def test_prose_is_none():
    r = nh.score("The harbour master keeps 47 lanterns.")
    assert r["format"] == "NONE" and not r["schema_ok"] and r["correct"] == 0 and len(r["missing"]) == 24


def test_partial_keys():
    d = dict(GOLDEN); [d.pop(k) for k in ("D2", "D3", "D4", "D5", "D6")]
    r = nh.score(json.dumps(d))
    assert not r["schema_ok"] and r["missing"] == ["D2", "D3", "D4", "D5", "D6"] and r["correct"] == 19


def test_duplicate_key_detected():
    s = reply().replace('"D1": "47"', '"D1": "52", "D1": "47"')
    r = nh.score(s)
    assert r["duplicates"] == ["D1"] and not r["schema_ok"]


def test_extra_key():
    r = nh.score(reply(Z9="x"))
    assert r["extra"] == ["Z9"] and not r["schema_ok"]


def test_list_value_rejected_and_breaks_schema():
    r = nh.score(reply(D1=["47"]))
    assert not r["schema_ok"] and r["per_question"]["D1"] is False


def test_v1_kept_for_history_and_shows_the_known_false_positive():
    assert nh.score_v1(reply(D1="147"))["per_question"]["D1"] is True       # the audited defect, kept as history
    assert nh.score_v1(reply(U2="November 2"))["per_question"]["U2"] is False


# ---- regression on the published run (skipped when the historical folder is not on this machine) ----
RUN = os.path.expanduser("~/qwen4-bench-logs/runs/20261227T171811Z/speed.jsonl")


@pytest.mark.skipif(not os.path.exists(RUN), reason="historical run not present")
def test_published_run_rescored():
    rows = [json.loads(l) for l in open(RUN)]
    rows = [r for r in rows if r.get("mode") == "bench" and r.get("suite") == "hard"]
    assert rows
    got = {}
    for r in rows:
        got.setdefault((r["label"], r["ctx"]), []).append(nh.score(r["content"])["correct"])
    for lab in ("B", "D"):
        for ctx in (16384, 32768):
            assert got[(lab, ctx)] == [24, 24, 24], (lab, ctx, got[(lab, ctx)])
    mis = [v for (lab, ctx), v in got.items() if lab == "mistral-small:22b" and ctx == 8192][0]
    import statistics
    assert statistics.median(mis) == 19
