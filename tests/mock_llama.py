"""Mock llama-server (stdlib) for the pilot tests: /health /tokenize /apply-template /completion (SSE), concurrency counters."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MARKER = "<|channel|>final<|message|>"


class MockLlama:
    def __init__(self, tok_delay=0.0005, prefill_rates=None, answer=None, hidden=0, ctx_train=None, hook=None):
        self.tok_delay, self.prefill_rates, self.answer, self.hidden = tok_delay, list(prefill_rates or []), answer, hidden
        self.ctx_train, self.hook, self.n_completions = ctx_train, hook, 0
        self.requests, self.active, self.max_active, self.lock = [], 0, 0, threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def _json(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models" and outer.ctx_train:
                    return self._json({"data": [{"id": "m", "meta": {"n_ctx_train": outer.ctx_train}}]})
                self._json({"status": "ok"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    return self._json({"tokens": list(range(len(body["content"].split())))})
                if self.path == "/apply-template":
                    return self._json({"prompt": "\n".join(m["content"] for m in body["messages"])})
                with outer.lock:
                    outer.requests.append(body); outer.active += 1; outer.max_active = max(outer.max_active, outer.active)
                    outer.n_completions += 1; n_now = outer.n_completions
                if outer.hook:
                    outer.hook(n_now)
                with outer.lock:
                    rate = outer.prefill_rates.pop(0) if outer.prefill_rates else 1000.0
                try:
                    pn = len(body["prompt"].split())
                    gen = body["n_predict"] if body.get("ignore_eos") else min(body["n_predict"], 12)
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                    toks = (["think "] * outer.hidden + [MARKER] if outer.hidden else [])
                    text = (outer.answer(body["prompt"]) if outer.answer else "")
                    for i in range(gen):
                        time.sleep(outer.tok_delay)
                        piece = toks[i] if i < len(toks) else (text if (text and i == len(toks)) else f"w{i} ")
                        self.wfile.write(("data: " + json.dumps({"content": piece}) + "\n\n").encode()); self.wfile.flush()
                    ev = {"content": "", "stop": True, "tokens_evaluated": pn, "tokens_predicted": gen, "truncated": False,
                          "stop_type": "limit", "timings": {"prompt_n": pn, "prompt_per_second": rate, "predicted_n": gen,
                                                            "predicted_per_second": 50.0}}
                    self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode()); self.wfile.flush()
                finally:
                    with outer.lock:
                        outer.active -= 1

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown(); self.httpd.server_close()
