"""Published raw data is intact (SHA256SUMS), anonymised, and the page-data tool runs on it."""
import hashlib
import json
import os
import re
import subprocess
import sys

import needles_hard as nh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
RUN = os.path.join(RES, "runs", "20261227T171811Z")


def test_sha256sums_match_every_file_and_cover_every_file():
    listed = {}
    for line in open(os.path.join(RES, "SHA256SUMS")):
        h, name = line.rstrip("\n").split("  ", 1)
        listed[name] = h
    on_disk = {os.path.relpath(os.path.join(d, n), RES) for d, _, ns in os.walk(RES) for n in ns} - {"SHA256SUMS"}
    assert set(listed) == on_disk
    for name, h in listed.items():
        assert hashlib.sha256(open(os.path.join(RES, name), "rb").read()).hexdigest() == h, name


def test_manifest_content():
    m = json.load(open(os.path.join(RES, "MANIFEST.json")))
    assert m["llama_cpp"] == {"release": "b13729", "commit": "a7309679fed956cbe27856a5e013835b8c658db5"}
    assert m["ollama"] == "0.40.16" and set(m["runs"]) == {"20261227T171811Z", "20261227T141756Z"}
    assert all(sz > 10**9 for sz in m["runs"]["20261227T171811Z"]["models"].values())
    assert "6d6c454" in m["statement"] and len(m["sha256"]) >= 80


def test_no_personal_data_in_published_runs():
    bad = re.compile("|".join(["sici" + "liano", "info" + "where", "/Us" + "ers/", "/home/(?!<user>)", r"@[a-z0-9-]+\.[a-z]+"]), re.I)
    for d, _, ns in os.walk(os.path.join(RES, "runs")):
        for n in ns:
            assert not bad.search(open(os.path.join(d, n), encoding="utf-8").read()), n


def test_published_run_rescore_csv_agrees_with_strict_scorer():
    import csv
    want = {}
    for r in csv.DictReader(open(os.path.join(RES, "rescore-v1-v2.csv"))):
        want[(r["run_id"], r["model_config"], int(r["ctx_requested"]), int(r["rep"]))] = int(r["score_v2"])
    for run in ("20261227T171811Z", "20261227T141756Z"):
        for line in open(os.path.join(RES, "runs", run, "speed.jsonl")):
            r = json.loads(line)
            if r.get("suite") == "hard":
                assert want[(run, r["label"], r["ctx"], r["run"])] == nh.score(r["content"])["correct"]


def test_build_page_data_tool(tmp_path):
    page = tmp_path / "page.html"
    page.write_text('<html><script id="labdata" type="application/json">{}</script></html>')
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "build_page_data.py"), RUN, str(page)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = json.loads(re.search(r'<script id="labdata"[^>]*>(.*?)</script>', page.read_text(), re.S)[1].replace("<\\/", "</"))
    assert {a["name"]: a["total"] for a in data["answers"]}["Qwen4-35B-A3B (4 bits)"] == 24
    assert data["race"]["Qwen4-35B-A3B (4 bits)"]["32768"][2] == 24
    assert data["race"]["mistral-small 22B"]["16384"][2:] == [None, "TRUNCATED"]
    assert data["race"]["phi4 14B"]["32768"][2:] == [None, "NA_CONTEXT"]
