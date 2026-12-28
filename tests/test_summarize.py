"""summarize.py shows a status, never a 0 score, for truncated / impossible cells, and both scorer versions."""
import json
import os
import subprocess
import sys

import needles_hard as nh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD = json.dumps({q[0]: ("unknown" if q[2] is None else q[2]) for q in nh.QUESTIONS})


def row(label, backend, ctx, run, prompt, content, **kw):
    return dict(mode="bench", suite="hard", run=run, cold=run == 1, label=label, backend=backend, model=label, ctx=ctx,
                prompt_tokens=prompt, prefill_tps=1000.0, gen_tokens=200, decode_tps=100.0, wall_s=3.0, content=content,
                score=nh.score_v1(content), **kw)


def test_status_instead_of_zero(tmp_path):
    rows = [row("B", "llama", 16384, r, 15000, GOLD) for r in (1, 2, 3)]
    rows += [row("mis", "ollama", 16384, r, 8195, "prose only") for r in (1, 2, 3)]
    rows += [dict(row("phi", "ollama", 32768, 1, None, ""), status="NA_CONTEXT", score=None, content=None)]
    (tmp_path / "speed.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    subprocess.run([sys.executable, "-I", os.path.join(ROOT, "summarize.py"), str(tmp_path)], check=True, capture_output=True)
    text = (tmp_path / "SUMMARY.md").read_text()
    assert "| B | 16384 | 15000 | OK | 24 | 24 |" in text
    assert "TRUNCATED (3/3)" in text and "NA_CONTEXT" in text
    mis = [l for l in text.splitlines() if l.startswith("| mis | 16384 | 8195") and "TRUNCATED" in l][0]
    assert [c.strip() for c in mis.split("|")[5:13]] == ["-"] * 8      # no score, no 0
    assert "v1 /24" in text and not (tmp_path / "RESUMO.md").exists()
