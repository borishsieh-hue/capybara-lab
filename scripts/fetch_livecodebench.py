"""Download LiveCodeBench files and check a contest-date window.

    python scripts/fetch_livecodebench.py --out data/lcb                       # test6.jsonl
    python scripts/fetch_livecodebench.py --out data/lcb --files test5.jsonl test6.jsonl
    python scripts/fetch_livecodebench.py --out data/lcb --check 2025-02-01:2025-04-30

Files come from the Hugging Face dataset livecodebench/code_generation_lite. test6.jsonl holds
the problems added in release v6 (February-April 2025). Existing files are not downloaded again.
``data/`` is git-ignored: the files are large and the tests are the benchmark's own.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from collections import Counter
from pathlib import Path

BASE = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/"


def fetch(name: str, out: Path) -> None:
    target = out / name
    if target.exists() and target.stat().st_size > 0:
        print(f"{name}: already here ({target.stat().st_size / 1e6:.0f} MB)")
        return
    partial = target.with_suffix(".part")
    print(f"{name}: downloading ...", flush=True)
    with urllib.request.urlopen(BASE + name) as resp, partial.open("wb") as fh:
        total = 0
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            total += len(chunk)
            if total % (50 << 20) < (1 << 20):
                print(f"  {total / 1e6:.0f} MB", flush=True)
    partial.rename(target)
    print(f"{name}: done ({total / 1e6:.0f} MB)")


def check(out: Path, window: str) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from capylab.eval.livecodebench import load_livecodebench

    start, end = window.split(":")
    problems, counts = load_livecodebench(f"livecodebench:{out}:{start}:{end}")
    kinds = Counter(p.interface for p in problems)
    levels = Counter(p.difficulty for p in problems)
    tests = [len(p.inputs) for p in problems]
    print(f"window {start} to {end}: {counts['in_window']} problems in the files")
    print(
        f"  usable {len(problems)} (standard input {kinds['stdin']}, function {kinds['functional']})"
    )
    print(f"  skipped {counts['unsupported']} (ListNode/TreeNode or unreadable)")
    print(f"  difficulty {dict(levels)}")
    if tests:
        print(
            f"  hidden tests per problem: min {min(tests)}, median {sorted(tests)[len(tests) // 2]}, max {max(tests)}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lcb")
    ap.add_argument("--files", nargs="*", default=["test6.jsonl"])
    ap.add_argument("--check", help="START:END ISO dates; report the usable problems")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.files and not args.check:
        for name in args.files:
            fetch(name, out)
    if args.check:
        check(out, args.check)


if __name__ == "__main__":
    main()
