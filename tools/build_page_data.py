#!/usr/bin/env python3
"""Inject the real test material (book text with planted facts, questions, answers per model) into a study page.

Usage: python3 tools/build_page_data.py <run_dir_of_hard_suite> <page.html>
  e.g. python3 tools/build_page_data.py results/runs/20261227T171811Z my-page.html
Replaces the content of <script id="labdata" type="application/json">...</script> in the page.

Every score is recomputed from the stored answer with the strict scorer (needles_hard.score). Times are a composition
of the runtime's own timings, in the "new prompt, weights loaded" regime: prompt tokens / prefill tok/s + generated
tokens / decode tok/s, median of the warm repeats for llama.cpp (no prompt cache) and the single cold attempt for Ollama
(its warm repeats reuse the prompt prefix). Cells whose request was truncated or impossible carry their status.
"""
import json
import statistics
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "remote"))
import needles_hard as nh  # noqa: E402
from status import derive_status, ps_context  # noqa: E402

CTX = 32768
ORDER = [("D", "Qwen4-35B-A3B (3 bits)"), ("B", "Qwen4-35B-A3B (4 bits)"), ("qwen3:14b", "qwen3 14B"),
         ("gemma4:latest", "gemma4 7,5B"), ("llama3.1:8b", "llama3.1 8B"), ("phi4:14b", "phi4 14B"),
         ("mistral-small:22b", "mistral-small 22B")]


def main(run_dir: Path, page: Path) -> None:
    prompt = (run_dir / f"bench-hard-{CTX}.txt").read_text()
    text = prompt.split("--- TEXT START ---\n", 1)[1].split("\n--- TEXT END ---", 1)[0]
    cats = ["D"] * 12 + ["U"] * 8 + ["H"] * 12 + ["C"] * 6 + ["A"] * 2  # order of nh.PLANTS
    plants = [{"cat": c, "s": s} for (_, s), c in zip(nh.PLANTS, cats)]
    rows = [json.loads(line) for line in (run_dir / "speed.jsonl").read_text().splitlines()
            if line.strip() and '"hard"' in line]
    cell_status = {}
    for r in rows:
        k = r["label"] if r["backend"] == "llama" else r["model"]
        ps = ps_context(str(run_dir), r["model"], r["ctx"]) if r["backend"] == "ollama" else None
        r["st"] = derive_status(dict(r, score=nh.score(r["content"] or "")), statistics.median(
            x["prompt_tokens"] for x in rows if x["backend"] == "llama" and x["ctx"] == r["ctx"]), ps)
        cell_status[(k, r["ctx"])] = r["st"] if cell_status.get((k, r["ctx"])) in (None, "OK") else cell_status[(k, r["ctx"])]
    answers = []
    for key, name in ORDER:
        r = next((x for x in rows if x["ctx"] == CTX and x["run"] == 1 and (x["label"] == key or x["model"] == key)), None)
        if r is None:
            continue
        sc = nh.score(r["content"] or "")
        got = {k: v for k, v in sc["answers"].items() if v is not None}
        answers.append({"name": name, "total": sc["correct"], "json": sc["format"] != "NONE", "format": sc["format"],
                        "schema_ok": sc["schema_ok"], "status": cell_status.get((key, CTX), "OK"),
                        "ok": sc["per_question"], "a": {k: str(v) for k, v in got.items()},
                        "raw": "" if sc["format"] != "NONE" else (r["content"] or "")[:400]})
    race = {}
    names = dict(ORDER)
    by = {}
    for r in rows:
        k = r["label"] if r["backend"] == "llama" else r["model"]
        by.setdefault((k, r["ctx"]), []).append(r)
    for (k, c), rs in by.items():
        # load-free times: llama.cpp warm runs (cache_prompt=false); Ollama cold run (warm reuses the prompt cache)
        base = [x for x in rs if not x["cold"]] if rs[0]["backend"] == "llama" else [x for x in rs if x["cold"]]
        med = lambda f: statistics.median(f(x) for x in base)
        read = med(lambda x: x["prompt_tokens"]) / med(lambda x: x["prefill_tps"])
        write = med(lambda x: x["gen_tokens"]) / med(lambda x: x["decode_tps"])
        score = int(statistics.median(nh.score(x["content"] or "")["correct"] for x in rs))
        if cell_status.get((k, c), "OK") in ("TRUNCATED", "NA_CONTEXT"):
            score = None      # a status, not a 0
        race.setdefault(names.get(k, k), {})[str(c)] = [round(read, 1), round(write, 1), score, cell_status.get((k, c), "OK")]
    race = {n: race[n] for _, n in ORDER if n in race}
    data = {"race": race, "text": text, "plants": plants,
            "questions": [{"id": q, "q": t, "gold": g} for q, t, g in nh.QUESTIONS], "answers": answers}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = page.read_text()
    new, n = re.subn(r'(<script id="labdata" type="application/json">).*?(</script>)',
                     lambda m: m.group(1) + blob + m.group(2), html, flags=re.S)
    if n != 1:
        sys.exit("labdata block not found")
    page.write_text(new)
    print(f"ok: {len(text)} chars of text, {len(answers)} models, page {len(new)} bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
