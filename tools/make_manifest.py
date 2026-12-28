#!/usr/bin/env python3
"""Rebuilds results/MANIFEST.json and results/SHA256SUMS from the files in results/.
Usage: python3 tools/make_manifest.py        (run from the repository root; nothing outside results/ is read)"""
import hashlib, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
RUNS = ["20261227T171811Z", "20261227T141756Z"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files():
    out = []
    for d, _, names in os.walk(RES):
        for n in names:
            rel = os.path.relpath(os.path.join(d, n), RES)
            if rel not in ("MANIFEST.json", "SHA256SUMS"):
                out.append(rel)
    return sorted(out)


def models(run):
    """Model files and byte sizes, read from the run's versions.txt (an `ls -la` of the model folders)."""
    found = {}
    for line in open(os.path.join(RES, "runs", run, "versions.txt")):
        m = re.match(r"-\S+\s+\d+\s+\S+\s+\S+\s+(\d+)\s+\w+\s+\d+\s+[\d:]+\s+(\S+\.gguf)$", line.strip())
        if m:
            found[m[2]] = int(m[1])
    return found


def main():
    vt = open(os.path.join(RES, "runs", RUNS[0], "versions.txt")).read().splitlines()
    commit = re.search(r"commit (\w+)", vt[0])[1]
    ollama = re.search(r'"version":"([^"]+)"', vt[2])[1]
    manifest = {
        "runs": {
            "20261227T171811Z": {"gpu": "exclusive (no foreign GPU process)", "published": True, "models": models("20261227T171811Z")},
            "20261227T141756Z": {"gpu": "shared with another process (about 5 GB of VRAM)", "published": False, "models": models("20261227T141756Z")},
        },
        "llama_cpp": {"release": "b13729", "commit": commit},
        "ollama": ollama,
        "gpu": vt[1],
        "statement": ("Both runs were executed with kit code whose scoring and client logic is identical to commit 6d6c454. "
                      "The strict scorer (v2), the request statuses and the other V1 corrections of 2026-12-28 were applied after "
                      "the runs: the stored answers were re-scored (results/rescore-v1-v2.csv), nothing was re-run, and the raw "
                      "files were copied unchanged except that the user name and home path were replaced by <user> and "
                      "/home/<user> (a host name would be <server>; none was present)."),
        "sha256": {f: sha(os.path.join(RES, f)) for f in files()},
    }
    json.dump(manifest, open(os.path.join(RES, "MANIFEST.json"), "w"), indent=1, sort_keys=True)
    with open(os.path.join(RES, "SHA256SUMS"), "w") as out:
        for f in files() + ["MANIFEST.json"]:
            out.write(f"{sha(os.path.join(RES, f))}  {f}\n")
    print(f"{len(manifest['sha256'])} files hashed")


if __name__ == "__main__":
    main()
