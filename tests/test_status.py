"""Status classification of every request (P0-02): a truncated or impossible request is never shown as a 0 score."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import client
import needles_hard as nh

GOLD_REPLY = json.dumps({q[0]: ("unknown" if q[2] is None else q[2]) for q in nh.QUESTIONS})


def ann(evaluated, requested=16384, used=16384, expected=15000, known=None, gen=300, n_predict=700, sc=None, max_ctx=None,
        server_truncated=False):
    sc = sc or nh.score(GOLD_REPLY)
    return client.annotate(dict(prompt_tokens=evaluated, gen_tokens=gen, server_truncated=server_truncated),
                           requested_ctx=requested, num_ctx_used=used, expected=expected, known=known, n_predict=n_predict,
                           sc=sc, max_ctx=max_ctx)


def test_ok():
    r = ann(15000)
    assert r["status"] == "OK" and not r["truncated"] and not r["output_capped"] and r["valid_json"] and r["valid_schema"]
    assert r["requested_ctx"] == 16384 and r["expected_prompt_tokens"] == 15000 and r["evaluated_prompt_tokens"] == 15000


def test_front_truncation_mistral_like():
    r = ann(8195, used=20480, expected=15000)          # about half of num_ctx survived
    assert r["truncated"] and r["status"] == "TRUNCATED"


def test_server_flag_means_truncated():
    assert ann(15000, server_truncated=True)["status"] == "TRUNCATED"


def test_model_with_fewer_tokens_is_not_truncated():
    r = ann(13900, used=20480, expected=15000)          # different tokenizer, still above 0.6 * num_ctx
    assert r["status"] == "OK"


def test_known_size_is_used_when_available():
    assert ann(13900, used=20480, expected=15000, known=15200)["status"] == "TRUNCATED"
    assert ann(15150, used=20480, expected=15000, known=15200)["status"] == "OK"


def test_na_context():
    r = ann(None, requested=32768, used=0, max_ctx=16384)
    assert r["status"] == "NA_CONTEXT"


def test_invalid_format_and_output_cap():
    r = ann(15000, sc=nh.score("The text says 47."), gen=700)
    assert r["status"] == "INVALID_FORMAT" and r["output_capped"] and not r["valid_json"]
    partial = nh.score(json.dumps({"D1": "47"}))
    r = ann(15000, sc=partial)
    assert r["status"] == "INVALID_FORMAT" and r["valid_json"] and not r["valid_schema"]


def test_truncated_has_priority_over_invalid_format():
    assert ann(8195, used=20480, sc=nh.score("prose"))["status"] == "TRUNCATED"


# ---- Ollama backend against a fake server: headroom and NA_CONTEXT -------------------------------------------
class Fake(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            out = {"model_info": {"phi3.context_length": 16384}}
            self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(out).encode()); return
        Fake.seen.append(body["options"]["num_ctx"])
        self.send_response(200); self.end_headers()
        self.wfile.write((json.dumps({"message": {"content": GOLD_REPLY}}) + "\n").encode())
        self.wfile.write((json.dumps({"done": True, "prompt_eval_count": 1000, "prompt_eval_duration": 10**9,
                                      "eval_count": 100, "eval_duration": 10**9, "load_duration": 0}) + "\n").encode())


@pytest.fixture
def server():
    s = HTTPServer(("127.0.0.1", 0), Fake); Fake.seen = []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def test_headroom_default_and_env(server, monkeypatch):
    monkeypatch.delenv("OLLAMA_CTX_HEADROOM", raising=False)
    o = client.Ollama(server, "x")
    assert o.num_ctx(8192, max_ctx=None) == 10240
    monkeypatch.setenv("OLLAMA_CTX_HEADROOM", "1.0")
    assert client.Ollama(server, "x").num_ctx(8192, max_ctx=None) == 8192
    assert client.Ollama(server, "x").num_ctx(8192, max_ctx=8192) == 8192     # never above the model maximum


def test_model_max_ctx_read_from_api_show(server):
    assert client.Ollama(server, "x").model_max_ctx() == 16384


def _run_cli(server, tmp_path, ctx, monkeypatch):
    (tmp_path / f"bench-hard-{ctx}.txt").write_text("prompt")
    (tmp_path / f"bench-hard-{ctx}.tokens").write_text("1000")
    out = tmp_path / "speed.jsonl"
    monkeypatch.setattr("sys.argv", ["client.py", "speed", "--backend", "ollama", "--url", server, "--model", "x",
                                     "--ctx", str(ctx), "--label", "X", "--out", str(out), "--bundle-dir", str(tmp_path),
                                     "--suite", "hard", "--text", "unused", "--n-predict", "700"])
    client.main()
    return [json.loads(l) for l in open(out)]


def test_cli_ok_row_has_every_field_and_both_scores(server, tmp_path, monkeypatch):
    monkeypatch.delenv("OLLAMA_CTX_HEADROOM", raising=False)
    (r,) = _run_cli(server, tmp_path, 8192, monkeypatch)
    assert r["status"] == "OK" and r["requested_ctx"] == 8192 and r["num_ctx_used"] == 10240 and Fake.seen == [10240]
    assert r["score"]["correct"] == 24 and r["score_v1"]["correct"] == 24 and r["expected_prompt_tokens"] == 1000


def test_cli_na_context_sends_no_request(server, tmp_path, monkeypatch):
    rows = _run_cli(server, tmp_path, 32768, monkeypatch)
    assert rows[0]["status"] == "NA_CONTEXT" and Fake.seen == []
