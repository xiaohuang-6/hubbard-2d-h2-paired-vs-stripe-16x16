#!/usr/bin/env python3
"""
Check for any path/email/token leaks across all plain text and .gz files in the repo,
and verify balanced $/$$ LaTeX delimiters in all Markdown files and zero .pyc files.
"""
import gzip
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORBIDDEN = [
    r"/psc" + r"ratch",
    r"/glo" + r"bal/",
    r"xhu" + r"ang6",
    r"login0\d",
    r"nid\d{6}",
    r"gho_[A-Za-z0-9]{10,}",
    r"ghp_[A-Za-z0-9]{10,}",
    r"sk-[A-Za-z0-9]{16,}",
    r"m54" + r"46",
    r"@duke\.edu",
    r"@nersc\.gov",
    r"@lbl\.gov",
    r"@gmail\.com",
]
PAT = re.compile("|".join(FORBIDDEN), re.I)


def main():
    leaks = 0
    pycs = 0
    bad_md = 0
    for dp, dns, fns in os.walk(REPO):
        dns[:] = [d for d in dns if d != ".git"]
        for fn in fns:
            fp = os.path.join(dp, fn)
            rel = os.path.relpath(fp, REPO)
            if fn.endswith(".pyc"):
                print(f"PYC: {rel}")
                pycs += 1
                continue
            data = None
            if fn.endswith(".gz"):
                with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
                    data = f.read()
            elif fn.endswith((".py", ".cpp", ".sh", ".md", ".json", ".jsonl", ".txt", ".csv", ".yml", ".yaml")):
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    data = f.read()
            if data is not None:
                for m in PAT.finditer(data):
                    print(f"LEAK in {rel}: {m.group(0)!r}")
                    leaks += 1
                if fn.endswith(".md"):
                    # Remove fenced code blocks and inline code before counting $ / $$
                    stripped = re.sub(r"```.*?```", "", data, flags=re.S)
                    stripped = re.sub(r"`[^`]*`", "", stripped)
                    dd = stripped.count("$$")
                    rem = stripped.replace("$$", "")
                    # Ignore \$ escaped dollar signs
                    rem = rem.replace(r"\$", "")
                    sd = rem.count("$")
                    if dd % 2 != 0 or sd % 2 != 0:
                        print(f"UNBALANCED $ in {rel}: $$={dd}, $={sd}")
                        bad_md += 1
    print(f"PYC_COUNT={pycs}")
    print(f"LEAK_HITS={leaks}")
    print(f"UNBALANCED_MD={bad_md}")
    sys.exit(0 if (pycs == 0 and leaks == 0 and bad_md == 0) else 1)


if __name__ == "__main__":
    main()
