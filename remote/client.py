#!/usr/bin/env python3
"""Lab client (stdlib only). English prompts by rule. Two backends with the SAME prompt and sampling:
  llama  = llama-server (Qwen4)        /apply-template + /completion (stream)
  ollama = Ollama (comparison models) /api/chat (stream)

speed:   client.py speed   --backend llama --ctx 8192 --run 1 --label B --out speed.jsonl --bundle-dir DIR
quality: client.py quality --backend ollama --model qwen3:14b --label QWEN3 --out quality.jsonl
longctx: client.py longctx --backend llama --ctx 32768 --bundle lc32k --label B --out longctx.jsonl
"""
import argparse, json, os, socket, sys, time, urllib.error, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from status import annotate  # noqa: E402,F401  (status of one request; see status.py)

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "cases")
SYSTEM_REVIEW = (
    "You are a senior code reviewer. Review the code you are given. Report only real defects: "
    "bugs, security issues, concurrency problems, resource leaks, cross-file contract or unit mismatches, "
    "and missing or insufficient tests. Do not report style preferences as defects. Answer ONLY with JSON of the form "
    '{"findings":[{"file":str,"line":int,"severity":"high|medium|low",'
    '"category":"bug|security|concurrency|resource|test|contract|other","explanation":str,"fix":str}]}. '
    'If the code has no real defect, answer {"findings":[]}.'
)
# Same sampling for every model: Qwen card, non-thinking profile, fixed seed.
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, seed=42)


TIMEOUT = 900


def post(url, path, body, timeout=None):
    timeout = timeout or TIMEOUT
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


SYSTEM = SYSTEM_REVIEW


def msgs(user):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def load_sizes(bundle_dir):
    try:
        return json.load(open(os.path.join(bundle_dir, "prompt-sizes.json")))
    except (OSError, json.JSONDecodeError):
        return {}


def save_size(bundle_dir, key, n):
    sizes = load_sizes(bundle_dir); sizes[key] = n
    json.dump(sizes, open(os.path.join(bundle_dir, "prompt-sizes.json"), "w"), indent=1)


def expected_tokens(be, path, text):
    """Prompt size with the Qwen4 tokenizer, stored next to the bundle (the other models reuse the number)."""
    side = path[:-4] + ".tokens"
    if os.path.exists(side):
        return int(open(side).read().strip())
    if isinstance(be, Llama):
        n = be.ntok(be.template(text)); open(side, "w").write(str(n)); return n
    return None


class Llama:
    def __init__(self, url): self.url = url

    def template(self, user):
        with post(self.url, "/apply-template", {"messages": msgs(user), "chat_template_kwargs": {"enable_thinking": False}}) as r:
            return json.load(r)["prompt"]

    def ntok(self, text):
        with post(self.url, "/tokenize", {"content": text}) as r:
            return len(json.load(r)["tokens"])

    def run(self, user, n_predict, ignore_eos, ctx):
        prompt = self.template(user)
        body = dict(prompt=prompt, n_predict=n_predict, stream=True, cache_prompt=False, ignore_eos=ignore_eos,
                    repeat_penalty=1.0, **SAMPLING)
        t0 = time.time(); ttft = None; out = []; tm = {}; n_chunks = 0; t_last = t0; keys = set(); trunc = False
        with post(self.url, "/completion", body) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                ev = json.loads(line[5:]); keys |= set(ev); trunc = trunc or bool(ev.get("truncated"))
                if ev.get("content"):
                    ttft = ttft or time.time() - t0; out.append(ev["content"]); n_chunks += 1; t_last = time.time()
                if ev.get("timings"):          # whichever event carries them (format varies by build)
                    tm = ev["timings"]
        wall = time.time() - t0
        # client clock fallback: one streamed chunk = one token in llama-server's native stream
        dec_client = round((n_chunks - 1) / (t_last - t0 - ttft), 2) if ttft and n_chunks > 1 and t_last - t0 > ttft else None
        return dict(wall_s=round(wall, 3), ttft_s=round(ttft or -1, 3),
                    prompt_tokens=tm.get("prompt_n") or self.ntok(prompt), prefill_tps=tm.get("prompt_per_second"),
                    gen_tokens=tm.get("predicted_n") or n_chunks, decode_tps=tm.get("predicted_per_second") or dec_client,
                    decode_tps_client=dec_client, stream_keys=sorted(keys),
                    server_truncated=trunc, draft_n=tm.get("draft_n"), draft_accepted=tm.get("draft_n_accepted"),
                    raw_timings=tm, content="".join(out))


class Ollama:
    def __init__(self, url, model): self.url, self.model, self.last_num_ctx = url, model, None

    def model_max_ctx(self):
        """Context length the model supports (Ollama /api/show), or None when unknown."""
        try:
            with post(self.url, "/api/show", {"model": self.model}, timeout=60) as r:
                info = json.load(r).get("model_info", {})
            vals = [v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)]
            return min(vals) if vals else None
        except (OSError, ValueError):
            return None

    def num_ctx(self, ctx, max_ctx=None):
        """num_ctx given to Ollama: the requested context times OLLAMA_CTX_HEADROOM (default 1.25), because the text was
        sized with the Qwen4 tokenizer and other tokenizers yield more tokens; never above the model's own maximum."""
        n = int(ctx * float(os.environ.get("OLLAMA_CTX_HEADROOM", "1.25")))
        return min(n, max_ctx) if max_ctx else n

    def run(self, user, n_predict, ignore_eos, ctx):
        body = dict(model=self.model, messages=msgs(user), stream=True, think=False, keep_alive="10m",
                    options=dict(num_ctx=self.last_num_ctx or ctx, num_predict=n_predict, repeat_penalty=1.0, **SAMPLING))
        t0 = time.time(); ttft = None; out = []; last = {}
        with post(self.url, "/api/chat", body) as r:
            for raw in r:
                ev = json.loads(raw)
                c = ev.get("message", {}).get("content")
                if c:
                    ttft = ttft or time.time() - t0; out.append(c)
                if ev.get("done"):
                    last = ev
        pe, pd = last.get("prompt_eval_count"), last.get("prompt_eval_duration") or 0
        ec, ed = last.get("eval_count"), last.get("eval_duration") or 0
        return dict(wall_s=round(time.time() - t0, 3), ttft_s=round(ttft or -1, 3),
                    prompt_tokens=pe, prefill_tps=round(pe / (pd / 1e9), 1) if pe and pd else None,
                    gen_tokens=ec, decode_tps=round(ec / (ed / 1e9), 1) if ec and ed else None,
                    load_s=round((last.get("load_duration") or 0) / 1e9, 2),
                    raw_timings={k: last.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count",
                                                          "prompt_eval_duration", "eval_count", "eval_duration")},
                    content="".join(out))


def case_files():
    return sorted(f for f in os.listdir(CASES) if f.endswith((".py", ".java")))


def speed_bundle(be, ctx, n_predict, bundle_dir):
    """Same text for every model: built once (with the Qwen4 tokenizer) and saved; the other models reuse it."""
    path = os.path.join(bundle_dir, f"speed-{ctx}.txt")
    if os.path.exists(path):
        return open(path).read()
    if not isinstance(be, Llama):
        raise SystemExit(f"speed bundle {path} missing: run a llama backend first")
    files = [(f, open(os.path.join(CASES, f)).read()) for f in case_files()]
    target = ctx - n_predict - 64
    parts = []; k = 0
    while True:
        cand = parts + [f"### File: module{k // len(files):03d}/{files[k % len(files)][0]}\n{files[k % len(files)][1]}\n"]
        if be.ntok(be.template("Review the following files.\n\n" + "".join(cand))) > target:
            break
        parts = cand; k += 1
    text = "Review the following files.\n\n" + "".join(parts)
    open(path, "w").write(text)
    return text


def text_bundle(be, ctx, n_predict, bundle_dir, text_path, suite="easy"):
    """Long public-domain text + invented facts at known depths + questions (needles.py), sized to the context
    with the Qwen4 tokenizer once and saved, so every model gets the SAME prompt."""
    import importlib
    needles = importlib.import_module("needles_hard" if suite == "hard" else "needles")
    path = os.path.join(bundle_dir, f"bench-{suite}-{ctx}.txt")
    if os.path.exists(path):
        return open(path).read()
    if not isinstance(be, Llama):
        raise SystemExit(f"bundle {path} missing: run a llama backend (Qwen4) first")
    full = open(text_path, encoding="utf-8", errors="ignore").read()
    start = full.find("Chapter I")                      # skip the Gutenberg header
    full = full[start if start > 0 else 0:]
    target = ctx - n_predict - 64
    lo, hi = 2000, len(full)
    while hi - lo > 2000:                                # binary search on characters, measured with the tokenizer
        mid = (lo + hi) // 2
        if be.ntok(be.template(needles.task(needles.insert(full[:mid])))) > target:
            hi = mid
        else:
            lo = mid
    text = needles.task(needles.insert(full[:lo]))
    open(path, "w").write(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["speed", "quality", "longctx"])
    ap.add_argument("--backend", choices=["llama", "ollama"], default="llama")
    ap.add_argument("--url")
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bundle-dir", default=".")
    ap.add_argument("--bundle", help="prefix of a gen_longctx.py bundle (longctx mode)")
    ap.add_argument("--suite", choices=["easy", "hard"], default="easy")
    ap.add_argument("--text", help="long plain-text file: speed mode summarizes a prefix of it instead of code")
    a = ap.parse_args()
    global TIMEOUT, SYSTEM
    TIMEOUT = 3600 if a.mode == "longctx" or a.ctx >= 16384 else 900
    if a.text:
        SYSTEM = "You are a helpful assistant."
    be = Llama(a.url or "http://127.0.0.1:18099") if a.backend == "llama" else Ollama(a.url or "http://127.0.0.1:11434", a.model)
    out = open(a.out, "a")
    base = dict(label=a.label, backend=a.backend, model=(a.model if a.backend == "ollama" else "qwen4-35b-a3b"), ctx=a.ctx)

    def emit(rec, keep_content):
        if not keep_content:
            rec.pop("content", None)
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(json.dumps({k: rec.get(k) for k in ("mode", "label", "ctx", "run", "case", "prompt_tokens", "ttft_s", "prefill_tps", "decode_tps", "wall_s")}))

    if a.mode == "speed":
        if a.text:   # benchmark: accuracy (hidden facts) + speed, same prompt for every model
            import importlib
            needles = importlib.import_module("needles_hard" if a.suite == "hard" else "needles")
            text = text_bundle(be, a.ctx, a.n_predict, a.bundle_dir, a.text, a.suite)
            expected = expected_tokens(be, os.path.join(a.bundle_dir, f"bench-{a.suite}-{a.ctx}.txt"), text)
            max_ctx = be.model_max_ctx() if isinstance(be, Ollama) else None
            used = be.num_ctx(a.ctx, max_ctx) if isinstance(be, Ollama) else a.ctx
            if isinstance(be, Ollama):
                be.last_num_ctx = used
            key = f"{base['model']}|{a.ctx}"
            known = load_sizes(a.bundle_dir).get(key)
            common = dict(mode="bench", suite=a.suite, run=a.run, cold=(a.run == 1), **base)
            if max_ctx and a.ctx > max_ctx:    # the model cannot hold this context at all: no request, a status
                rec = annotate(dict(prompt_tokens=None, gen_tokens=None), requested_ctx=a.ctx, num_ctx_used=0, expected=expected,
                               known=known, n_predict=a.n_predict, sc=dict(json_ok=False), max_ctx=max_ctx)
                emit(dict(**common, score=None, **rec), True)
                print(f"  status NA_CONTEXT: model maximum {max_ctx} < requested {a.ctx}")
                return
            try:
                res = be.run(text, a.n_predict, False, a.ctx)
            except (socket.timeout, TimeoutError) as e:
                emit(dict(**common, requested_ctx=a.ctx, status="TIMEOUT", error=repr(e)), True); sys.exit(1)
            except (urllib.error.URLError, OSError, ValueError) as e:
                emit(dict(**common, requested_ctx=a.ctx, status="ERROR", error=repr(e)), True); sys.exit(1)
            sc = needles.score(res["content"])
            rec = annotate(res, requested_ctx=a.ctx, num_ctx_used=used, expected=expected, known=known, n_predict=a.n_predict,
                           sc=sc, max_ctx=max_ctx)
            score_v1 = needles.score_v1(res["content"]) if hasattr(needles, "score_v1") else None
            emit(dict(**common, score=sc, score_v1=score_v1, **rec), True)
            if rec["status"] == "OK" and rec.get("prompt_tokens"):
                save_size(a.bundle_dir, key, rec["prompt_tokens"])
            print(f"  status {rec['status']} correct {sc['correct']}/{sc['total']} " + (json.dumps(sc.get('by_cat')) if a.suite == "hard" else f"(simple {sc['single']}, linking facts {sc['multihop']})"))
        else:
            text = speed_bundle(be, a.ctx, a.n_predict, a.bundle_dir)
            emit(dict(mode="speed", run=a.run, cold=(a.run == 1), **base, **be.run(text, a.n_predict, True, a.ctx)), False)
    elif a.mode == "quality":
        for f in case_files():
            code = open(os.path.join(CASES, f)).read()
            emit(dict(mode="quality", case=f, **base, **be.run(f"Review this file.\n\n### File: {f}\n{code}", 1500, False, a.ctx)), True)
    else:
        text = open(a.bundle + ".txt").read()
        emit(dict(mode="longctx", case=os.path.basename(a.bundle), **base, **be.run(text, 2048, False, a.ctx)), True)


if __name__ == "__main__":
    main()
