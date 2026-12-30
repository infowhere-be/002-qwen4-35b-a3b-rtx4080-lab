"""Scorer tests on generated documents and on hand-written equivalent / hostile answers."""
import json

import pytest

from corpus import gen, score as sc

DOCS = [gen.make_doc(s, scn, "8k") for s in (101, 102) for scn in ("B", "E")]


def render_gold(q, variant):
    g, k = q["gold"], q["gold_kind"]
    if k == "number":
        return [str(g), f"{g} items", f"about"[:0] + f"{g}.0", {5: "five"}.get(g, str(g))][variant % 4]
    if k == "date":
        return [gen.render_date(g, 0), gen.render_date(g, 1), gen.render_date(g, 2), g][variant % 4]
    if k == "time":
        return [g, gen.render_time(g, 1), gen.render_time(g, 2), gen.render_time(g, 0)][variant % 4]
    return g if k == "unknown" else q["accept"][0] if variant % 2 == 0 else f"the {q['accept'][0]}"


@pytest.mark.parametrize("variant", range(4))
def test_gold_in_equivalent_forms_is_accepted(variant):
    for d in DOCS:
        ans = {q["id"]: render_gold(q, variant) for q in d["questions"]}
        for typed in (True, False):
            res = sc.score(json.dumps(ans), d["questions"])
            assert res["format"] == "STRICT" and res["schema_ok"] and res["correct"] == 24, res["per_question"]
        assert res["by_type"]["count"] == {"correct": 4, "total": 4}


def test_reject_values_are_rejected():
    for d in DOCS:
        for q in d["questions"]:
            for bad in q["reject"]:
                if q["gold_kind"] == "date":
                    bad = gen.render_date(bad, 0)
                elif q["gold_kind"] == "time":
                    bad = gen.render_time(bad, 2)
                assert not sc.judge(q, bad), (q["question"], bad)
        for q in (q for q in d["questions"] if q["type"] != "absent"):
            assert not sc.judge(q, "unknown") and not sc.judge(q, "")
        for q in (q for q in d["questions"] if q["type"] == "absent"):
            assert not sc.judge(q, "1234") and not sc.judge(q, "unknown, probably 1234")
            assert not sc.judge(q, "unknown, probably unknown")
            assert sc.judge(q, "Unknown.") and sc.judge(q, "not mentioned in the text")


Q = lambda kind, gold, **k: dict(id="Q", type="direct", gold_kind=kind, gold=gold, accept=k.get("accept", []), reject=k.get("reject", []))


@pytest.mark.parametrize("ans,ok", [
    ("47", True), (47, True), ("47.0", True), ("forty-seven", True), ("forty seven lanterns", True), ("47 brass lanterns", True),
    ("52", False), ("47 or 52", False), ("about 47", False), ("probably 47", False), ("not 47", False), ("48", False),
    ("fifty-two", False), ("", False), (True, False), (["47"], False), ({"a": 47}, False)])
def test_number_normaliser(ans, ok):
    assert sc.judge(Q("number", 47, reject=[52]), ans) is ok


@pytest.mark.parametrize("ans,ok", [("one hundred and five", True), ("105", True), ("1,05", False), ("a hundred", False)])
def test_number_words_hundreds(ans, ok):
    assert sc.judge(Q("number", 105), ans) is ok


def test_thousands_separator():
    assert sc.judge(Q("number", 1200), "1,200") and sc.judge(Q("number", 1200), "twelve hundred")


@pytest.mark.parametrize("ans,ok", [
    ("1814-03-09", True), ("9 March 1814", True), ("March 9, 1814", True), ("9th of March 1814", True),
    ("the ninth of March, 1814", True), ("9 Mar 1814", True), ("09/03/1814", False), ("21/03/1814", False),
    ("1814-03-10", False), ("March 1814", False), ("9 March 1815", False), ("9 March 1814 or 2 November 1816", False),
    ("not 9 March 1814", False), ("probably 9 March 1814", False), ("2 November 1816", False)])
def test_date_normaliser(ans, ok):
    assert sc.judge(Q("date", "1814-03-09", reject=["1816-11-02"]), ans) is ok


def test_date_second_of_november_and_slash_forms():
    q = Q("date", "1816-11-02")
    assert sc.judge(q, "the second of November 1816") and sc.judge(q, "2nd November 1816")
    assert sc.judge(Q("date", "1816-11-21"), "21/11/1816") and sc.judge(Q("date", "1816-11-21"), "11/21/1816")


@pytest.mark.parametrize("gold,ans,ok", [
    ("08:30", "08:30", True), ("08:30", "8:30 am", True), ("08:30", "half past eight in the morning", True),
    ("08:30", "half past eight", True), ("08:30", "8.30", False), ("08:30", "eight thirty", True),
    ("08:30", "20:30", False), ("08:30", "half past eight in the evening", False), ("08:30", "8:30 pm", False),
    ("07:00", "seven o'clock in the morning", True), ("07:00", "7 am", True), ("07:00", "7:00 a.m.", True),
    ("16:45", "a quarter to five in the afternoon", True), ("16:45", "4:45 in the afternoon", True),
    ("16:45", "16:45", True), ("16:45", "04:45", False), ("16:45", "a quarter to five in the morning", False),
    ("19:15", "a quarter past seven in the evening", True), ("19:15", "7:15 pm", True), ("19:15", "seven fifteen", True),
    ("06:20", "twenty past six in the morning", True), ("06:20", "ten past six", False),
    ("08:30", "08:30 or 09:00", False), ("08:30", "probably half past eight", False), ("08:30", "not 08:30", False),
    # minutes 01-12 followed by am/pm are minutes, not a second "10 pm" reading (review of 30/12/2026, 5 real answers)
    ("14:10", "2:10 PM", True), ("14:10", "2:10\u202fPM", True), ("14:10", "2:10 p.m.", True), ("09:10", "9:10 AM", True),
    ("11:05", "11:05 am", True), ("23:12", "11:12 pm", True), ("09:10", "9:10 pm", False), ("14:10", "2:10 am", False),
    ("22:00", "10 pm", True), ("10:00", "10 am", True),
    # an hour in digits with "o'clock" is the same reading as its word form
    ("16:00", "4 o'clock", True), ("16:00", "4 o'clock in the afternoon", True), ("16:00", "4 o'clock in the morning", False),
    ("07:00", "7 o\u2019clock", True)])
def test_time_normaliser(gold, ans, ok):
    assert sc.judge(Q("time", gold), ans) is ok


@pytest.mark.parametrize("ans,ok", [
    ("ravenmoss", True), ("Ravenmoss", True), ("the password is 'ravenmoss'", True), ("copperfinch", False),
    ("ravenmoss and copperfinch", False), ("not ravenmoss", False), ("maybe ravenmoss", False),
    ("raven", False), ("unknown", False), ("unknown, probably ravenmoss", False)])
def test_text_normaliser(ans, ok):
    assert sc.judge(Q("text", "ravenmoss", accept=["ravenmoss"], reject=["copperfinch"]), ans) is ok


@pytest.mark.parametrize("ans,ok", [
    ("unknown", True), ("Unknown", True), ("unknown.", True), ("not mentioned", True), ("the text does not say", True),
    ("N/A", True), ("not stated in the text", True), ("unknown, probably 12", False), ("probably unknown", False),
    ("12", False), ("I think it is 1850", False), ("", False)])
def test_unknown_kind(ans, ok):
    assert sc.judge(Q("unknown", "unknown"), ans) is ok


# ------------------------------------------------------------------ format, schema, duplicates
def test_format_schema_and_counts():
    qs = DOCS[0]["questions"]
    ans = {q["id"]: render_gold(q, 0) for q in qs}
    good = json.dumps(ans)
    r = sc.score("```json\n" + good + "\n```", qs)
    assert r["format"] == "STRICT" and r["schema_ok"] and r["correct"] == 24 and r["total"] == 24
    r = sc.score("Sure, here it is: " + good + " Hope this helps.", qs)
    assert r["format"] == "EXTRACTED" and r["correct"] == 24
    r = sc.score("no json here", qs)
    assert r["format"] == "NONE" and not r["schema_ok"] and r["correct"] == 0 and len(r["missing"]) == 24
    miss = dict(ans); miss.pop("Q03")
    r = sc.score(json.dumps(miss), qs)
    assert not r["schema_ok"] and r["missing"] == ["Q03"] and r["correct"] == 23
    extra = dict(ans, Q99="x")
    r = sc.score(json.dumps(extra), qs)
    assert not r["schema_ok"] and r["extra"] == ["Q99"] and r["correct"] == 24
    dup = good[:-1] + ', "Q01": "zzz"}'
    r = sc.score(dup, qs)
    assert r["duplicates"] == ["Q01"] and not r["schema_ok"]
    nested = dict(ans, Q02=["a", "b"])
    r = sc.score(json.dumps(nested), qs)
    assert not r["schema_ok"] and not r["per_question"]["Q02"]
    assert set(r["by_type"]) == set(gen.TYPES) and sum(v["total"] for v in r["by_type"].values()) == 24


def test_wrong_answers_score_zero_and_by_type_counts():
    qs = DOCS[0]["questions"]
    r = sc.score(json.dumps({q["id"]: "banana" for q in qs}), qs)
    assert r["correct"] == 0 and r["schema_ok"]
    # an all-"unknown" run gets exactly the 4 absent questions
    r = sc.score(json.dumps({q["id"]: "unknown" for q in qs}), qs)
    assert r["correct"] == 4 and r["by_type"]["absent"] == {"correct": 4, "total": 4}
