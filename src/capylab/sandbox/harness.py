"""Execution harness. Runs INSIDE the sandbox, standard library only.

Reads one JSON job from stdin:
    {"code": str, "entry": str, "calls": [[arg, ...], ...], "per_call_timeout": float,
     "audit": bool}
Writes one line to stdout, prefixed with a sentinel so that anything the
untrusted code prints cannot be mistaken for the result:
    @@CAPYLAB_RESULT@@{"load_error": str|null, "results": [{"ok", "value", "error"}, ...]}

``audit`` installs a PEP 578 audit hook that refuses network, process and
file-write events. It is defence in depth for the subprocess backend; the
real boundary is the Docker backend (no network, read-only FS, limits).
"""

import io
import json
import math
import signal
import sys
import traceback

SENTINEL = "@@CAPYLAB_RESULT@@"

_BLOCKED_PREFIXES = (
    "socket.",
    "subprocess.",
    "os.system",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.fork",
    "os.forkpty",
    "os.kill",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.rename",
    "os.mkdir",
    "os.chmod",
    "os.chown",
    "shutil.",
    "ctypes.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
    "webbrowser.",
)


def _audit_hook(event, args):
    if event.startswith(_BLOCKED_PREFIXES):
        raise PermissionError(f"blocked by sandbox: {event}")
    if event == "open":
        mode = args[1] if len(args) > 1 else "r"
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & 0b11
        )
        if writing:
            raise PermissionError("blocked by sandbox: file write")


class _CallTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _CallTimeout()


def _to_jsonable(value, depth=0):
    if depth > 50:
        raise ValueError("value nested too deeply")
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "nan"}
        if math.isinf(value):
            return {"__float__": "inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, list | tuple):
        return [_to_jsonable(v, depth + 1) for v in value]
    if isinstance(value, set | frozenset):
        items = [_to_jsonable(v, depth + 1) for v in value]
        try:
            return {"__set__": sorted(items, key=lambda x: json.dumps(x, sort_keys=True))}
        except TypeError:
            return {"__set__": items}
    if isinstance(value, dict):
        return {
            "__dict__": [
                [_to_jsonable(k, depth + 1), _to_jsonable(v, depth + 1)] for k, v in value.items()
            ]
        }
    raise TypeError(f"unsupported return type {type(value).__name__}")


def main():
    raw = sys.stdin.read()
    job = json.loads(raw)
    real_stdout = sys.stdout
    out = {"load_error": None, "results": []}

    if job.get("audit"):
        sys.addaudithook(_audit_hook)

    sys.stdout = io.StringIO()  # swallow anything the untrusted code prints
    namespace = {"__name__": "candidate"}
    per_call = float(job.get("per_call_timeout", 2.0))
    has_alarm = hasattr(signal, "setitimer")
    if has_alarm:
        signal.signal(signal.SIGALRM, _on_alarm)

    try:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, per_call)
        exec(compile(job["code"], "<candidate>", "exec"), namespace)
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
        fn = namespace.get(job["entry"])
        if not callable(fn):
            raise NameError(f"function {job['entry']!r} is not defined")
    except _CallTimeout:
        out["load_error"] = "timeout while loading code"
    except BaseException as exc:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
        out["load_error"] = f"{type(exc).__name__}: {exc}"

    if out["load_error"] is None:
        for args in job["calls"]:
            try:
                if has_alarm:
                    signal.setitimer(signal.ITIMER_REAL, per_call)
                value = fn(*json.loads(json.dumps(args)))  # fresh copy per call
                if has_alarm:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                out["results"].append({"ok": True, "value": _to_jsonable(value), "error": None})
            except _CallTimeout:
                out["results"].append({"ok": False, "value": None, "error": "timeout"})
            except RecursionError:
                if has_alarm:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                out["results"].append({"ok": False, "value": None, "error": "RecursionError"})
            except BaseException as exc:
                if has_alarm:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
                out["results"].append({"ok": False, "value": None, "error": tb[:300]})

    sys.stdout = real_stdout
    real_stdout.write(SENTINEL + json.dumps(out) + "\n")
    real_stdout.flush()


if __name__ == "__main__":
    main()
