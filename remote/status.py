"""Status of one benchmark request. Shared by the client (while running), summarize.py and tools/build_page_data.py
(old runs without status)."""
import json
import os
import re


def annotate(rec, *, requested_ctx, num_ctx_used, expected, known, n_predict, sc, max_ctx):
    """Status of one request (never a bare 0): OK, TRUNCATED, NA_CONTEXT, INVALID_FORMAT (TIMEOUT/ERROR are set by the
    caller). `expected` = prompt size with the Qwen4 tokenizer; `known` = size measured for THIS model when available;
    `sc` = the scorer's result. Truncation = the evaluated prompt is below 98 % of the known size, or (size unknown) below
    98 % of the Qwen4-tokenizer size AND no more than 60 % of the context actually given (front cut: about half of num_ctx
    survives); a model whose tokenizer simply yields fewer tokens stays OK."""
    ev = rec.get("prompt_tokens")
    rec = dict(rec)
    na = bool(max_ctx) and requested_ctx > max_ctx
    if known:
        cut = ev is not None and ev < 0.98 * known
    else:
        cut = ev is not None and bool(expected) and ev < 0.98 * expected and bool(num_ctx_used) and ev <= 0.6 * num_ctx_used
    cut = cut or bool(rec.get("server_truncated"))
    valid_json = bool(sc.get("format", "STRICT" if sc.get("json_ok") else "NONE") != "NONE")
    valid_schema = bool(sc.get("schema_ok", sc.get("json_ok")))
    capped = rec.get("gen_tokens") is not None and rec.get("gen_tokens") == n_predict
    status = "NA_CONTEXT" if na else "TRUNCATED" if cut else "INVALID_FORMAT" if not (valid_json and valid_schema) else "OK"
    rec.update(requested_ctx=requested_ctx, num_ctx_used=num_ctx_used, expected_prompt_tokens=expected,
               evaluated_prompt_tokens=ev, truncated=cut, output_capped=capped, valid_json=valid_json,
               valid_schema=valid_schema, status=status)
    return rec


def derive_status(r, expected, ps_ctx=None):
    """Status for a row written before the client recorded it. `expected` = Qwen4-tokenizer prompt size of the same
    bundle (median of the llama.cpp rows at that context); `ps_ctx` = context_length Ollama reported for the loaded
    model (below the requested context = the model cannot hold it). Rows that already carry a status keep it."""
    if r.get("status"):
        return r["status"]
    sc = r.get("score") or {}
    if ps_ctx and ps_ctx < r["ctx"]:
        return "NA_CONTEXT"
    ev = r.get("prompt_tokens")
    if r.get("backend") == "ollama" and ev is not None and expected and ev < 0.98 * expected and ev <= 0.6 * r["ctx"]:
        return "TRUNCATED"
    if r.get("server_truncated"):
        return "TRUNCATED"
    return "OK" if sc.get("json_ok", True) else "INVALID_FORMAT"


def ps_context(run_dir, model, ctx):
    """context_length Ollama reported (ollama-ps-<model>-<ctx>.json) for the model loaded at this requested context."""
    f = os.path.join(run_dir, f"ollama-ps-{re.sub(r'[:/]', '_', model)}-{ctx}.json")
    try:
        ms = json.load(open(f)).get("models", [])
        return ms[0].get("context_length") if ms else None
    except (OSError, ValueError):
        return None
