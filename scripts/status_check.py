"""One-shot status of the current LiveCodeBench pilot (prints only summaries, no traces)."""

import glob
import json
import random
from collections import Counter
from pathlib import Path

from capylab.eval.frozen_memory import load_snapshot


def count(path):
    try:
        return len(json.loads(Path(path).read_text()))
    except (OSError, ValueError):
        return None


print("== Progress (attempts done)")
for d in sorted(glob.glob("runs/test40x3-*")) + sorted(glob.glob("runs/test40-*-s4[234]")):
    print(f"  {d}: {count(d + '/tasks.json')}")

print("\n== U+2011 in first solutions, and how many of those failed")
hit = fail = 0
for f in glob.glob("runs/test40*/tasks.json"):
    for r in json.loads(Path(f).read_text()):
        if chr(0x2011) in (r.get("initial") or ""):
            hit += 1
            fail += not r.get("A")
print(f"  with U+2011: {hit}, failed: {fail}")

for run in ("runs/stream-jan2-tester", "runs/stream-jan2-hidden"):
    ls = load_snapshot(run, 51)
    print(f"\n== {run}: {len(ls)} lessons, by author {dict(Counter(x.author for x in ls))}")
    random.seed(1)
    if run.endswith("hidden"):
        for x in random.sample(ls, min(8, len(ls))):
            print(f"  [{x.author}] {x.text[:220]}")

print("\n== False successes while building memory (Tester judge): task, who judged, difficulty")
rows = json.loads(Path("runs/stream-jan2-tester/stream.json").read_text())
for r in rows:
    if r.get("judged") == "solved" and not r.get("A"):
        print(
            f"  {r['task']:22} {r.get('judged_by')!s:16} {r.get('difficulty')}"
            f"  visible tests {r.get('visible_tests')}"
        )
