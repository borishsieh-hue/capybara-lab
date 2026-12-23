import shutil
import subprocess

import pytest

from capylab.config import SandboxConfig
from capylab.judge import check_reference, failure_feedback, judge
from capylab.sandbox import DockerSandbox, values_equal
from capylab.sandbox.base import encode_expected, parse_output


def test_basic_call_and_encoding(sandbox):
    res = sandbox.run("def f(x):\n    return (x, {x}, {'k': x}, float('nan'))\n", "f", [[1]])
    assert res.usable
    assert res.results[0].value == [
        1,
        {"__set__": [1]},
        {"__dict__": [["k", 1]]},
        {"__float__": "nan"},
    ]


def test_prints_do_not_corrupt_result(sandbox):
    res = sandbox.run("def f(x):\n    print('@@CAPYLAB_RESULT@@{}')\n    return 7\n", "f", [[0]])
    assert res.results[0].value == 7


def test_per_call_timeout(sandbox):
    res = sandbox.run("def f(x):\n    while True:\n        pass\n", "f", [[1], [2]])
    assert [r.error for r in res.results] == ["timeout", "timeout"]


@pytest.mark.parametrize(
    "code",
    [
        "import socket\ndef f(x):\n    socket.create_connection(('1.1.1.1', 80))\n",
        "import subprocess\ndef f(x):\n    subprocess.run(['true'])\n",
        "def f(x):\n    open('pwned.txt', 'w').write('x')\n",
        "import os\ndef f(x):\n    os.remove('/etc/hostname')\n",
    ],
)
def test_side_effects_blocked(sandbox, code):
    res = sandbox.run(code, "f", [[1]])
    assert not res.results[0].ok
    assert "blocked by sandbox" in res.results[0].error


def test_hard_exit_is_fatal(sandbox):
    res = sandbox.run("import os\ndef f(x):\n    os._exit(0)\n", "f", [[1]])
    assert res.fatal_error and not res.usable


def test_load_error(sandbox):
    res = sandbox.run("def f(x):\n    return x\n", "g", [[1]])
    assert res.load_error and "not defined" in res.load_error


def test_values_equal_tolerance_and_types():
    assert values_equal(0.1 + 0.2, 0.3)
    assert not values_equal(True, 1)
    assert values_equal([1, [2.0]], [1, [2]])
    big = 10**400  # larger than any float (e.g. a factorial): compared exactly, no OverflowError
    assert values_equal(big, big)
    assert not values_equal(big, big + 1)
    assert not values_equal(big, 1.5)
    assert values_equal({"__dict__": [["a", 1], ["b", 2]]}, {"__dict__": [["b", 2], ["a", 1]]})
    assert not values_equal([1, 2], [1, 2, 3])


def test_encode_expected_matches_harness():
    assert encode_expected((1, 2)) == [1, 2]
    assert encode_expected({"a": 1}) == {"__dict__": [["a", 1]]}


def test_parse_output_without_sentinel():
    assert parse_output("garbage", 1).fatal_error


def test_reference_check(task, sandbox):
    assert check_reference(task, sandbox) == []
    bad = task.model_copy(update={"reference_solution": "def parse_money(text):\n    return 0.0\n"})
    assert check_reference(bad, sandbox)


def test_judge_valid_invalid_pass_fail(task, sandbox):
    buggy = "def parse_money(text):\n    return float(text.replace('$', '').replace(',', ''))\n"
    report = judge(task, buggy, [["$10"], [""], [12]], ["parsing", "empty_input", "type"], sandbox)
    assert report.n_valid == 2  # [12] crashes the reference -> invalid test
    assert report.n_invalid == 1
    assert report.n_passed == 1  # "" breaks the buggy code
    assert not report.all_passed
    assert "expected 0.0" in failure_feedback(report)


def test_judge_candidate_load_error(task, sandbox):
    report = judge(task, "def parse_money(text):\n    retur\n", [["$1"]], [], sandbox)
    assert report.n_valid == 1 and report.n_passed == 0


def test_docker_command_hardening():
    cmd = DockerSandbox(SandboxConfig(memory_mb=256)).command("x")
    for flag in (
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--pids-limit",
        "no-new-privileges",
    ):
        assert flag in cmd
    assert cmd[cmd.index("--memory") + 1] == "256m"
    assert "65534:65534" in cmd


def _docker_ok() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True, check=False).returncode == 0


@pytest.mark.docker
@pytest.mark.skipif(not _docker_ok(), reason="Docker daemon not available")
def test_docker_sandbox_blocks_network():
    sb = DockerSandbox(SandboxConfig(timeout_s=2.0))
    ok = sb.run("def f(x):\n    return x + 1\n", "f", [[1]])
    assert ok.results[0].value == 2
    net = sb.run(
        "import socket\ndef f(x):\n    socket.create_connection(('1.1.1.1', 80), timeout=1)\n    return 'up'\n",
        "f",
        [[1]],
    )
    assert not (net.usable and net.results[0].ok)
