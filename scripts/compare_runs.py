"""Per-problem comparison of paired runs on the same problems (first solution and final).

    python scripts/compare_runs.py runs/test40-empty runs/test40-tester runs/test40-hidden ...
        [--lessons runs/test40-hidden-picks] [--source configs/paired_livecodebench40.yaml]

The first run is the reference (usually empty memory). Prints, per problem, whether the first
solution (first) and the final solution (final) passed the hidden tests in each run, the
problems where any run differs from the reference, and for the run given with --lessons, the
lessons shown on those problems. Reads only tasks.json, manifest.json and the memory run.db.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def rows(run: Path) -> dict[str, dict]:
    """Completed rows by task. ``name=dir1,dir2`` joins runs on the same problems as attempts."""
    text = str(run)
    if "," in text or "=" in text:
        dirs = text.split("=", 1)[-1].split(",")
        out = {}
        for i, d in enumerate(dirs):
            for task, r in rows(Path(d)).items():
                base, _, attempt = task.partition("#")
                out[f"{base}#{i}.{attempt or 0}"] = r  # keep attempts within each run
        return out
    data = json.loads((run / "tasks.json").read_text(encoding="utf-8"))
    return {r["task"]: r for r in data if r.get("status") == "complete"}


def label(run: Path) -> str:
    text = str(run)
    return text.split("=", 1)[0] if "=" in text else run.name


def rates(run: Path) -> dict[str, tuple[float, float, int]]:
    """Per problem: share of attempts solved at first, after repairs, and attempt count."""
    groups: dict[str, list[dict]] = {}
    for task, r in rows(run).items():
        groups.setdefault(task.split("#")[0], []).append(r)
    return {
        t: (
            sum(bool(r.get("A")) for r in rs) / len(rs),
            sum(bool(r.get("B")) for r in rs) / len(rs),
            len(rs),
        )
        for t, rs in groups.items()
    }


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test over problems that differ (ties dropped)."""
    from math import comb

    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def sampled_report(runs: list[Path]) -> None:
    """Runs with several attempts per problem: success rates and per-problem comparison."""
    tables = {label(r): rates(r) for r in runs}
    names = list(tables)
    ref = names[0]
    common = sorted(set.intersection(*(set(t) for t in tables.values())))
    print(f"{len(common)} problems in all runs; reference: {ref}\n")
    print("Mean success rate per problem (first solution / after repairs; attempts per problem):")
    for n in names:
        t = tables[n]
        a = sum(t[x][0] for x in common) / len(common)
        b = sum(t[x][1] for x in common) / len(common)
        k = sorted({t[x][2] for x in common})
        print(f"  {n:30} {a:6.1%} / {b:6.1%}   attempts {k}")
    for idx, what in ((0, "first solution"), (1, "after repairs")):
        print(f"\nVersus {ref}, {what}: problems with a higher / lower rate, sign test p")
        for n in names[1:]:
            up = sum(1 for x in common if tables[n][x][idx] > tables[ref][x][idx])
            down = sum(1 for x in common if tables[n][x][idx] < tables[ref][x][idx])
            diff = sum(tables[n][x][idx] - tables[ref][x][idx] for x in common) / len(common)
            print(
                f"  {n:30} {up:3} / {down:3}   mean change {diff:+.1%}   p={sign_test(up, down):.2f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="run dirs, or name=dir1,dir2,... joined")
    ap.add_argument("--lessons", type=Path, help="Run whose shown lessons to print on changes")
    ap.add_argument("--source", type=Path, help="Paired YAML, to print difficulty")
    args = ap.parse_args()

    if any(any("#" in t for t in rows(r)) for r in args.runs):
        sampled_report(args.runs)
        return
    tables = {label(r): rows(r) for r in args.runs}
    names = list(tables)
    ref = names[0]
    tasks = sorted(set.intersection(*(set(t) for t in tables.values())))
    difficulty = {}
    if args.source:
        import yaml

        from capylab.config import PairedConfig
        from capylab.eval.heldout import load_heldout

        cfg = PairedConfig.model_validate(yaml.safe_load(args.source.read_text()))
        for p in load_heldout(cfg.source, limit=cfg.limit, seed=cfg.seed):
            difficulty[p.task_id] = p.difficulty or "?"

    def mark(r, key):
        return "Y" if r.get(key) else "."

    print(f"{len(tasks)} problems in all runs; reference: {ref}\n")
    print("Solved (first solution / final):")
    for name in names:
        t = tables[name]
        a = sum(1 for x in tasks if t[x].get("A"))
        b = sum(1 for x in tasks if t[x].get("B"))
        print(f"  {name:28} {a:3} / {b:3}")
    for key, what in (("A", "first solution"), ("B", "final")):
        print(f"\nVersus {ref} ({what}): gained / lost")
        for name in names[1:]:
            gained = [x for x in tasks if tables[name][x].get(key) and not tables[ref][x].get(key)]
            lost = [x for x in tasks if tables[ref][x].get(key) and not tables[name][x].get(key)]
            print(f"  {name:28} +{len(gained)} / -{len(lost)}")

    changed = [
        x for x in tasks if len({(tables[n][x].get("A"), tables[n][x].get("B")) for n in names}) > 1
    ]
    width = max(len(n) for n in names)
    print(f"\nProblems that differ between runs ({len(changed)}); cells are first/final:")
    print("  " + "task".ljust(22) + "diff    " + "  ".join(n[:width].rjust(width) for n in names))
    for x in changed:
        cells = "  ".join(
            (mark(tables[n][x], "A") + "/" + mark(tables[n][x], "B")).rjust(width) for n in names
        )
        print(f"  {x[:22]:22}{difficulty.get(x, ''):8}{cells}")
    never = [x for x in tasks if not any(tables[n][x].get("B") for n in names)]
    always = [x for x in tasks if all(tables[n][x].get("A") for n in names)]
    print(f"\nSolved by no run: {len(never)}; solved at first by every run: {len(always)}")

    if args.lessons:
        from capylab.eval.frozen_memory import load_snapshot

        manifest = json.loads((args.lessons / "manifest.json").read_text(encoding="utf-8"))
        mem = manifest["config"]["memory"]
        by_id = {x.id: x for x in load_snapshot(mem["run"], mem["generation"])}
        shown = rows(args.lessons)
        print(f"\nLessons shown in {args.lessons.name} on the problems that differ:")
        for x in changed:
            r = shown.get(x, {})
            res = f"first {'pass' if r.get('A') else 'fail'}, final {'pass' if r.get('B') else 'fail'}"
            print(f"\n- {x} ({difficulty.get(x, '?')}; {res})")
            for role, ids in (
                r.get("memory_ids_by_role") or {"both": r.get("memory_ids", [])}
            ).items():
                for i in ids:
                    lesson = by_id.get(i)
                    if lesson:
                        print(f"    [{role}] ({lesson.author}, {lesson.skill}) {lesson.text[:160]}")


if __name__ == "__main__":
    main()
