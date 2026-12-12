"""Sandbox backends.

``DockerSandbox`` is the security boundary used for experiments: no network,
read-only root FS, non-root user, dropped capabilities, memory/CPU/PID limits.

``SubprocessSandbox`` is for development and CI where Docker is unavailable.
It applies rlimits, an empty environment, a throwaway working directory and
the harness audit hook, but it is NOT a security boundary (no network
isolation). Never run untrusted model output with it outside a disposable VM.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Any

from capylab.config import SandboxConfig
from capylab.sandbox.base import HARNESS_PATH, ExecResult, build_job, parse_output


def _wall_budget(cfg: SandboxConfig, n_calls: int) -> float:
    # load + each call may use the per-call limit, plus interpreter start-up slack
    return cfg.timeout_s * (n_calls + 1) + 5.0


class SubprocessSandbox:
    name = "subprocess"

    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg

    def _limits(self, cpu_s: int) -> Any:
        mem = self.cfg.memory_mb * 1024 * 1024

        def apply() -> None:  # runs in the child before exec
            import resource

            os.setsid()
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
            # Darwin rejects RLIMIT_AS on current macOS. Fixtures only.
            if sys.platform != "darwin":
                resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        return apply

    def run(self, code: str, entry: str, calls: list[list[Any]]) -> ExecResult:
        job = build_job(code, entry, calls, self.cfg.timeout_s, audit=True)
        wall = _wall_budget(self.cfg, len(calls))
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="capylab-") as cwd:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-B", "-S", str(HARNESS_PATH)],
                    input=job,
                    capture_output=True,
                    text=True,
                    timeout=wall,
                    cwd=cwd,
                    env={"PYTHONHASHSEED": "0"},
                    preexec_fn=self._limits(int(wall) + 1) if os.name == "posix" else None,
                )
            except subprocess.TimeoutExpired:
                return ExecResult(
                    fatal_error=f"wall-clock timeout after {wall:.0f}s",
                    wall_s=time.monotonic() - started,
                )
        res = parse_output(proc.stdout[: self.cfg.max_output_bytes], len(calls))
        if res.fatal_error and proc.returncode < 0:
            res.fatal_error += f" (killed by signal {-proc.returncode})"
        res.wall_s = time.monotonic() - started
        return res


class DockerSandbox:
    name = "docker"

    def __init__(self, cfg: SandboxConfig, docker_bin: str = "docker"):
        self.cfg = cfg
        self.docker_bin = docker_bin

    def command(self, container_name: str) -> list[str]:
        mem = f"{self.cfg.memory_mb}m"
        return [
            self.docker_bin, "run", "--rm", "-i",
            "--name", container_name,
            "--network", "none",
            "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
            "--memory", mem,
            "--memory-swap", mem,
            "--cpus", "1",
            "--pids-limit", "64",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "--env", "PYTHONHASHSEED=0",
            "-v", f"{HARNESS_PATH}:/sandbox/harness.py:ro",
            self.cfg.image,
            "python", "-I", "-B", "/sandbox/harness.py",
        ]  # fmt: skip

    def run(self, code: str, entry: str, calls: list[list[Any]]) -> ExecResult:
        job = build_job(code, entry, calls, self.cfg.timeout_s, audit=True)
        wall = _wall_budget(self.cfg, len(calls)) + 5.0  # container start-up
        name = f"capylab-{uuid.uuid4().hex[:12]}"
        started = time.monotonic()
        try:
            proc = subprocess.run(
                self.command(name), input=job, capture_output=True, text=True, timeout=wall
            )
        except subprocess.TimeoutExpired:
            subprocess.run([self.docker_bin, "kill", name], capture_output=True, check=False)
            return ExecResult(
                fatal_error=f"wall-clock timeout after {wall:.0f}s",
                wall_s=time.monotonic() - started,
            )
        res = parse_output(proc.stdout[: self.cfg.max_output_bytes], len(calls))
        if res.fatal_error:
            if proc.returncode == 137:
                res.fatal_error += " (container killed: likely out of memory)"
            elif proc.returncode in (125, 126, 127):
                res.fatal_error = (
                    f"docker failed to start the container: {proc.stderr.strip()[:300]}"
                )
        res.wall_s = time.monotonic() - started
        return res


def make_sandbox(cfg: SandboxConfig) -> SubprocessSandbox | DockerSandbox:
    if cfg.backend == "docker":
        return DockerSandbox(cfg)
    if cfg.backend == "subprocess":
        return SubprocessSandbox(cfg)
    raise ValueError(f"unknown sandbox backend {cfg.backend!r}")
