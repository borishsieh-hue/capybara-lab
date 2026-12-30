"""Private paired-run archives. Only the harness accesses these files."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from capylab.agents.prompts import PAIRED_VERSION
from capylab.config import PairedConfig
from capylab.eval.frozen_memory import FrozenMemory
from capylab.eval.heldout import HeldoutProblem, load_heldout
from capylab.eval.paired import Pair
from capylab.eval.paired_metrics import summarize, usage
from capylab.llm.base import make_client
from capylab.sandbox.backends import make_sandbox
from capylab.tracing import Tracer, read_trace, sanitize


def _manifest(
    cfg: PairedConfig, tasks: list[HeldoutProblem], memory: FrozenMemory | None = None
) -> dict:
    image = None
    if cfg.sandbox.backend == "docker":
        image = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", cfg.sandbox.image],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    package = Path(__file__).parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode())
        digest.update(path.read_bytes())
    packages = ["pydantic", "httpx", "pyyaml"]
    if cfg.source in ("humaneval+", "mbpp+"):
        packages.append("evalplus")
    return dict(
        config=cfg.model_dump(mode="json"),
        prompt_version=PAIRED_VERSION,
        python=platform.python_version(),
        packages={p: version(p) for p in packages},
        source_sha256=digest.hexdigest(),
        image_id=image,
        memory=memory.fingerprint() if memory is not None else None,
        tasks=[
            dict(
                task=p.task_id,
                inputs=p.inputs,
                sha256=hashlib.sha256(p.model_dump_json().encode()).hexdigest(),
            )
            for p in tasks
        ],
    )


def _save(path: Path, data: object) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _export(out: Path, rows: list[dict], planned: int) -> dict:
    summary = summarize(rows, planned)
    _save(out / "summary.json", summary)
    flat = []
    for row in rows:
        fields = {
            k: v
            for k, v in row.items()
            if k not in {"calls", "initial", "terminal", "sandbox_s", "role_wall_s"}
        }
        fields.update({f"{key}_wall_s": value for key, value in row.get("role_wall_s", {}).items()})
        flat.append(dict(**fields, sandbox_s=sum(row["sandbox_s"].values()), **usage(row["calls"])))
    temp = out / "tasks.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in flat for k in row)))
        writer.writeheader()
        writer.writerows(flat)
    temp.replace(out / "tasks.csv")
    return summary


def _interrupted(row: dict, trace: Path) -> None:
    """Recover known usage, never silently buy another attempt after a crash."""
    calls = {}
    started = None
    if trace.exists():
        for event in read_trace(trace):
            if event["task"] != row["task"]:
                continue
            if started is None:
                started = event["ts"]
            row["wall_s"] = event["ts"] - started
            if "call" in event:
                call = event["call"]
                calls[call["call_id"]] = call
            if event["node"] == "execution":
                times = row["sandbox_s"]
                times[event["stage"]] = times.get(event["stage"], 0) + event["result"]["wall_s"]
    row.update(status="interrupted", calls=list(calls.values()))


def run_paired(
    cfg: PairedConfig, out: Path, *, resume: bool = False, allow_paid: bool = False
) -> dict:
    if cfg.llm.provider != "mock" and not allow_paid:
        raise ValueError("Live inference requires --allow-paid")
    if cfg.llm.provider == "mock" and cfg.source in {"humaneval+", "mbpp+"}:
        raise ValueError("Use smoke or local JSONL for offline mock execution")
    client = make_client(cfg.llm)
    tasks = load_heldout(cfg.source, limit=cfg.limit, seed=cfg.seed, max_inputs=cfg.max_inputs)
    if not tasks or len({p.task_id for p in tasks}) != len(tasks):
        raise ValueError("A nonempty benchmark with unique task IDs is required")
    n_problems = len(tasks)
    if cfg.samples > 1:  # all problems once, then again: partial runs stay balanced
        tasks = [
            p.model_copy(update={"task_id": f"{p.task_id}#{i}"})
            for i in range(cfg.samples)
            for p in tasks
        ]
    memory = None
    if cfg.memory is not None:
        if cfg.memory.kind == "examples":
            from capylab.eval.examples import ExampleMemory

            memory = ExampleMemory.from_config(cfg.memory, cfg.seed)
        else:
            memory = FrozenMemory.from_config(cfg.memory, cfg.seed)
    manifest = _manifest(cfg, tasks, memory)
    key_env = cfg.llm.api_key_env
    if sanitize(manifest, key_env) != manifest:
        raise ValueError("Remove credentials from the run configuration or dataset")
    sandbox_cfg = cfg.sandbox
    if manifest["image_id"]:
        # Execute the inspected image even if its tag changes during a run.
        sandbox_cfg = sandbox_cfg.model_copy(update={"image": manifest["image_id"]})
    sandbox = make_sandbox(sandbox_cfg)
    if not resume:
        out.mkdir(parents=True, exist_ok=False, mode=0o700)
    manifest_path = out / "manifest.json"
    checkpoint = out / "tasks.json"
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            saved.pop("started_utc")
            if saved != manifest:
                raise ValueError("Run configuration, code, environment or tasks changed")
            rows = json.loads(checkpoint.read_text(encoding="utf-8"))
            if [r["task"] for r in rows] != [p.task_id for p in tasks[: len(rows)]]:
                raise ValueError("Checkpoint task mismatch")
        else:
            _save(manifest_path, dict(**manifest, started_utc=datetime.now(UTC).isoformat()))
            rows = []
            _save(checkpoint, rows)
        path = out / "trace.jsonl"
        trace = Tracer(path, out.name, key_env=key_env)
        pending = bool(rows and rows[-1]["status"] == "pending")
        finished = rows[:-1] if pending else rows
        archived = finished[-1]["trace_bytes"] if finished else 0
        size = path.stat().st_size if path.exists() else 0
        if size < archived or (not pending and size != archived):
            raise ValueError("Trace and checkpoint disagree")
        if pending:
            _interrupted(rows[-1], path)
            rows[-1]["trace_bytes"] = size
            _save(checkpoint, rows)
        summary = _export(out, rows, len(tasks))
        for index, p in enumerate(tasks[len(rows) :], start=len(rows)):
            active = dict(task=p.task_id, status="pending", calls=[], wall_s=0, sandbox_s={})
            _save(checkpoint, [*rows, active])
            sample = index // n_problems
            base = cfg.sample_seed if cfg.sample_seed is not None else cfg.seed
            run_cfg = cfg
            if sample or base != cfg.seed:  # a different sampling seed for each attempt
                run_cfg = cfg.model_copy(update={"seed": (base or 0) + sample})
            row = Pair(run_cfg, client, sandbox, trace, p, memory=memory).run()
            row["sample"] = sample
            row["trace_bytes"] = path.stat().st_size
            rows.append(sanitize(row, key_env))
            _save(checkpoint, rows)
            summary = _export(out, rows, len(tasks))
            if row["status"] == "infrastructure_failure":
                break
        return summary
