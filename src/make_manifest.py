#!/usr/bin/env python3
"""Generate manifest.json with SHA-256 digests of all core code, data, weights, and samples."""
import hashlib
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = {}
    for root_sub in ("src", "tests", "data"):
        base = os.path.join(REPO, root_sub)
        if not os.path.isdir(base):
            continue
        for dp, dns, fns in os.walk(base):
            dns[:] = sorted(d for d in dns if d not in ("__pycache__", "models", "logs"))
            for fn in sorted(fns):
                if fn.endswith(".pyc") or fn.endswith(".npz"):
                    continue
                fp = os.path.join(dp, fn)
                rel = os.path.relpath(fp, REPO).replace("\\", "/")
                files[rel] = sha256_file(fp)
    for top in ("verify.sh", "proof.md", "README.md", "log.md", "LICENSE"):
        fp = os.path.join(REPO, top)
        if os.path.exists(fp):
            files[top] = sha256_file(fp)
    tp = os.path.join(REPO, "trace", "events.jsonl")
    if os.path.exists(tp):
        files["trace/events.jsonl"] = sha256_file(tp)
    m4 = os.path.join(REPO, "data", "models", "model_4x4_dBCS.txt")
    if os.path.exists(m4):
        files["data/models/model_4x4_dBCS.txt"] = sha256_file(m4)
    out = {"schema": "pc4354-h2-manifest-v1", "files": dict(sorted(files.items()))}
    with open(os.path.join(REPO, "manifest.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote manifest.json ({len(files)} files)")


if __name__ == "__main__":
    main()
