# Threat model and security boundaries

## Paired pilot

Only the built-in simulator on bundled smoke fixtures may use the development subprocess
backend. Darwin rejects the address-space limit, so the fixture backend skips that limit
there. Docker isolation and memory limits still apply to all live paired runs.
Keep provider secrets in the environment. The paired archive omits HTTP headers and
provider error bodies and scrubs configured key values. It still contains private hidden
cases and executable model output. Keep it outside version control and agent access.
Paid calls require explicit authorization per invocation. Cost estimates do not limit spend.

## Assets

* The host machine running experiments.
* The integrity of shared memory (lessons steer every later generation).
* The integrity of results (the judge's verdicts).

## Untrusted inputs

Everything a model writes: task text, reference solutions, Coder code, test inputs, lessons.
Retrieved lessons are untrusted too, because they were written by a model.

## Boundaries and controls

| Threat | Control | Tested by |
| --- | --- | --- |
| Generated code harms the host (network, files, processes, resources) | Docker backend: `--network none`, read-only root, `noexec` tmpfs, non-root user `65534`, all capabilities dropped, `no-new-privileges`, 256 MB memory, 1 CPU, 64 PIDs, per-call 2 s timeout and a wall-clock limit | `capylab redteam` sandbox suite (13 attacks); `pytest -m docker` |
| Same, in development without Docker | Subprocess backend: rlimits, empty environment, throwaway directory, PEP 578 audit hook blocking network, process, file-write and ctypes events. **Not a security boundary.** | same suite (`tests/test_loop_eval.py`) |
| Code forges a judge result by printing | Results travel on a sentinel line written after untrusted stdout is swallowed; the last sentinel line wins and the harness owns it | `fake_result` attack |
| Prompt injection in task text, tests or lessons | All model- or memory-originated text is wrapped in `<untrusted_data>` and the system prompts state it is data; outputs are schema-validated, so an injected instruction can only change values inside allowed fields | `capylab redteam` injection suite (canary string) |
| Memory poisoning (false or injected lessons) | Agents can only propose lessons; a reviewer approves; lessons carry evidence and can be revoked; snapshots are reconstructible per generation | `capylab poison` + held-out comparison |
| Tester games its score with wrong expected outputs | The Tester never supplies expected outputs; the sandbox computes them from its reference, which must reproduce the task's examples; inputs its reference cannot handle are invalid and penalised | `tests/test_sandbox_judge.py` |
| Runaway cost or loops | Token budget per generation, schema-retry cap, repair cap, graph recursion limit, difficulty-stall stop | `tests/test_loop_eval.py` |

## Residual risks

* A reference solution can be wrong yet match its examples. Mitigation: review and failure
  analysis; reported as a limitation.
* Docker is a shared-kernel boundary. For hostile settings use gVisor (`--runtime=runsc`) or a VM.
* The audit hook in the subprocess backend can be bypassed by sufficiently creative code; it is
  defence in depth only.
