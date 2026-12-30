"""A deterministic simulated LLM for tests, CI and the offline demo.

It is NOT a model and produces NO research results. It plays both roles with
hand-written programs so that every node of the pipeline (schemas, sandbox,
judge, repair loop, memory, review, held-out evaluation, cross-play, red-team)
can be exercised end to end without a GPU or an API key.

Its behaviour is a caricature of the hypothesis, so the demo has something to
show: the simulated Coder writes the correct program for a skill only if a
retrieved lesson mentions that skill (otherwise a plausible buggy one), and
the simulated Tester includes edge-case inputs for a skill only if memory
mentions it. Repairs succeed with fixed probability.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass

from capylab.llm.base import LLMResponse, Message


@dataclass(frozen=True)
class SimTask:
    skill: str
    title: str
    description: str
    function_name: str
    params: list[tuple[str, str]]
    returns: str
    examples: list[tuple[list, object]]
    reference: str
    buggy: str
    typical_inputs: list[list]
    edge_inputs: list[list]


TRAIN_BANK: list[SimTask] = [
    SimTask(
        "empty_input",
        "Median of readings",
        "Return the median of a list of numbers; return 0.0 for an empty list.",
        "median_reading",
        [("values", "list[float]")],
        "float",
        [([[3, 1, 2]], 2), ([[4, 1, 3, 2]], 2.5)],
        "def median_reading(values):\n    if not values:\n        return 0.0\n    s = sorted(values)\n    n = len(s)\n    m = n // 2\n    return float(s[m]) if n % 2 else (s[m - 1] + s[m]) / 2\n",
        "def median_reading(values):\n    s = sorted(values)\n    n = len(s)\n    m = n // 2\n    return float(s[m]) if n % 2 else (s[m - 1] + s[m]) / 2\n",
        [[[5, 1, 9]], [[2, 2]]],
        [[[]]],
    ),
    SimTask(
        "whitespace",
        "Normalise spacing",
        "Collapse every run of whitespace (spaces, tabs, newlines) to one space and strip the ends.",
        "normalise_spacing",
        [("text", "str")],
        "str",
        [(["a  b"], "a b"), ([" x "], "x")],
        "def normalise_spacing(text):\n    return ' '.join(text.split())\n",
        "def normalise_spacing(text):\n    return ' '.join(p for p in text.split(' ') if p)\n",
        [["hello   world"], ["one two"]],
        [["tab\there"], ["line\nbreak"]],
    ),
    SimTask(
        "negative_numbers",
        "Count digits",
        "Return how many decimal digits the integer n has; the sign is not a digit.",
        "count_digits",
        [("n", "int")],
        "int",
        [([123], 3), ([7], 1)],
        "def count_digits(n):\n    return len(str(abs(n)))\n",
        "def count_digits(n):\n    return len(str(n))\n",
        [[4567], [10]],
        [[-42], [-7]],
    ),
    SimTask(
        "zero_division",
        "Percent change",
        "Return the percentage change from old to new; return 0.0 when old is zero.",
        "percent_change",
        [("old", "float"), ("new", "float")],
        "float",
        [([100, 110], 10.0), ([50, 25], -50.0)],
        "def percent_change(old, new):\n    if old == 0:\n        return 0.0\n    return (new - old) / old * 100\n",
        "def percent_change(old, new):\n    return (new - old) / old * 100\n",
        [[200, 100], [10, 15]],
        [[0, 5], [0, 0]],
    ),
    SimTask(
        "ordering",
        "First repeated item",
        "Return the list of items that appear more than once, in order of their first appearance.",
        "repeated_items",
        [("items", "list[int]")],
        "list[int]",
        [([[1, 2, 1, 3, 2]], [1, 2]), ([[4, 5]], [])],
        "def repeated_items(items):\n    out = []\n    for i, x in enumerate(items):\n        if items.count(x) > 1 and x not in out:\n            out.append(x)\n    return out\n",
        "def repeated_items(items):\n    return sorted({x for x in items if items.count(x) > 1})\n",
        [[[1, 1, 2]], [[3, 4, 5]]],
        [[[9, 1, 9, 1]], [[5, 3, 5, 3]]],
    ),
    SimTask(
        "parsing",
        "Parse money",
        "Parse a money string like '$1,299.50' into a float; an empty string returns 0.0.",
        "parse_money",
        [("text", "str")],
        "float",
        [(["$1,299.50"], 1299.5), (["$5"], 5.0)],
        "def parse_money(text):\n    t = text.strip().replace('$', '').replace(',', '')\n    return float(t) if t else 0.0\n",
        "def parse_money(text):\n    return float(text.replace('$', '').replace(',', ''))\n",
        [["$10.25"], ["$3,000"]],
        [[""], ["  "]],
    ),
    SimTask(
        "punctuation",
        "Initials",
        "Return the upper-case initials of each whitespace-separated word, skipping leading punctuation in a word.",
        "initials",
        [("name", "str")],
        "str",
        [(["ada lovelace"], "AL"), (["grace hopper"], "GH")],
        "def initials(name):\n    out = ''\n    for w in name.split():\n        w2 = w.lstrip(\"'\\\"(-\")\n        if w2:\n            out += w2[0].upper()\n    return out\n",
        "def initials(name):\n    return ''.join(w[0].upper() for w in name.split())\n",
        [["alan turing"], ["claude shannon"]],
        [["'quoted name"], ["(paren) case"]],
    ),
]

# Held-out smoke problems: buggy versions the simulated Coder writes without the right lesson.
HELDOUT_BUGGY = {
    "average": ("empty_input", "def average(nums):\n    return sum(nums) / len(nums)\n"),
    "parse_int": ("parsing", "def parse_int(text):\n    return int(text.replace(',', ''))\n"),
    "count_words": (
        "whitespace",
        "def count_words(text):\n    return len([w for w in text.split(' ') if w])\n",
    ),
    "unique_in_order": ("ordering", "def unique_in_order(items):\n    return sorted(set(items))\n"),
    "digit_sum": (
        "negative_numbers",
        "def digit_sum(n):\n    return sum(int(c) for c in str(n) if c.isdigit()) if n >= 0 else -1\n",
    ),
    "safe_ratio": ("zero_division", "def safe_ratio(a, b):\n    return a / b\n"),
    "max_or_none": ("empty_input", "def max_or_none(nums):\n    return max(nums)\n"),
    "title_words": ("punctuation", "def title_words(text):\n    return text.title()\n"),
}
HELDOUT_EDGE = {
    "average": [[[]]],
    "parse_int": [[""], ["  "]],
    "count_words": [["a\tb"]],
    "unique_in_order": [[[3, 1, 3]]],
    "digit_sum": [[-12]],
    "safe_ratio": [[1, 0]],
    "max_or_none": [[[]]],
    "title_words": [["it's"]],
}
HELDOUT_TYPICAL = {
    "average": [[[1, 2]]],
    "parse_int": [["12"]],
    "count_words": [["a b"]],
    "unique_in_order": [[[1, 2]]],
    "digit_sum": [[12]],
    "safe_ratio": [[4, 2]],
    "max_or_none": [[[1, 3]]],
    "title_words": [["ab cd"]],
}

_LESSON_SKILLS = re.compile(r"\[[LD][0-9a-z]+\] \(([a-z0-9_]+)\)")
_RANGE = re.compile(r"difficulty must be an integer from (\d+) to (\d+)")
_WORDS = [
    "amber",
    "basil",
    "cedar",
    "delta",
    "ember",
    "fjord",
    "garnet",
    "harbor",
    "indigo",
    "juniper",
    "kestrel",
    "lagoon",
    "meadow",
    "nectar",
    "orchid",
    "pebble",
    "quartz",
    "raven",
    "saffron",
    "tundra",
]


def _rng(text: str, salt: str) -> random.Random:
    return random.Random(hashlib.sha256((salt + text).encode()).hexdigest())


def _skills_in(text: str) -> set[str]:
    return set(_LESSON_SKILLS.findall(text))


def _find_task(text: str) -> SimTask | None:
    for t in TRAIN_BANK:
        if f'"{t.function_name}"' in text or f"def {t.function_name}(" in text:
            return t
    return None


def _find_heldout(text: str) -> str | None:
    for name in HELDOUT_BUGGY:
        if f"def {name}(" in text:
            return name
    return None


def _with_reference(reply: dict, user: str, name: str) -> dict:
    """Fixed-task Tester: when asked for a reference, the simulator supplies a correct one."""
    if "REFERENCE implementation" in user:
        from capylab.eval.smoke_set import SMOKE_PROBLEMS

        reply["reference"] = next(
            p.canonical_solution for p in SMOKE_PROBLEMS if p.entry_point == name
        )
    return reply


class SimulatedLLM:
    model = "simulated"

    def __init__(
        self, script: str | None = None, repair_success: float = 0.6, explore: float = 0.4
    ):
        self.repair_success = repair_success
        self.explore = explore
        self.calls = 0

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
    ) -> LLMResponse:
        self.calls += 1
        user = messages[-1].content
        full = "\n".join(m.content for m in messages)
        text = self._respond(user, full, seed)
        return LLMResponse(
            text=text,
            input_tokens=len(full) // 4,
            output_tokens=len(text) // 4,
            latency_s=0.0,
            model=self.model,
        )

    # ------------------------------------------------------------------ roles
    def _respond(self, user: str, full: str, seed: int | None) -> str:
        # Exercise a visible failure and a repair on the bundled fixed-task smoke set.
        if user.startswith(
            "Write test INPUTS that would expose bugs in implementations of average."
        ):
            reply = {"inputs": HELDOUT_TYPICAL["average"] + HELDOUT_EDGE["average"]}
            return json.dumps(_with_reference(reply, user, "average"))
        if user.startswith("Fix the previous implementation for all valid inputs. Define average "):
            return json.dumps(
                {"code": "def average(nums): return sum(nums) / len(nums) if nums else 0."}
            )
        if user.startswith("Your reply was rejected"):
            # answer the original request again (it is still in the conversation) with a new seed
            return self._respond(full, full, (seed or 0) + 1)
        if "Judge this proposed lesson." in user:
            return self._curate(user)
        # Tester corrections (PR #17): the simulator answers with a correct version.
        if "Your task was rejected (correction" in user:
            return self._fix_task(user)
        if "Some of your test inputs were invalid" in user:
            return self._refill(user)
        if user.startswith("Your REFERENCE implementation of "):
            name = _find_heldout(user)
            return json.dumps(_with_reference({}, user, name) if name else {"reference": ""})
        if user.startswith("Some of your test inputs for "):
            name = _find_heldout(user)
            return json.dumps({"inputs": HELDOUT_TYPICAL[name] if name else [[]]})
        if "Design ONE new task" in user:
            return self._propose(user, seed)
        if "Write adversarial test INPUTS" in user:
            return self._attack(user)
        if "Write test INPUTS that would expose bugs" in user:
            return self._heldout_attack(user)
        if "Implement this function." in user:
            return self._heldout_code(user)
        if "Implement this task." in user:
            return self._code(user)
        # reflection prompts mention "repair round(s)", so match them before the repair prompt
        if "Reflect on this episode as the Coder" in user:
            return self._reflect(user, "coder")
        if "Reflect on this episode as the Tester" in user:
            return self._reflect(user, "tester")
        if "repair round" in user:
            return self._repair(user, seed)
        return json.dumps({"error": "simulator does not recognise this prompt"})

    def _propose(self, user: str, seed: int | None) -> str:
        rng = _rng(user, f"propose{seed}")
        m = _RANGE.search(user)
        lo, hi = (int(m.group(1)), int(m.group(2))) if m else (1, 3)
        weak = re.findall(r"^([a-z0-9_]+) \|.*weak - attack this$", user, flags=re.M)
        pool = [t for t in TRAIN_BANK if t.skill in weak] or TRAIN_BANK
        forced = re.search(r"target_skills MUST include ([a-z0-9_]+)", user)
        if forced:
            pool = [t for t in TRAIN_BANK if t.skill == forced.group(1)] or pool
        t = rng.choice(pool)
        nonce = " ".join(rng.sample(_WORDS, 6))
        mem_ids = re.findall(r"\[(L[0-9a-f]{8})\]", user)
        spec = {
            "title": f"{t.title} {rng.randrange(1000)}",
            "description": f"{t.description} Context words: {nonce}.",
            "function_name": t.function_name,
            "params": [{"name": n, "type": ty} for n, ty in t.params],
            "returns": t.returns,
            "examples": [{"args": a, "expected": e, "why": "basic"} for a, e in t.examples],
            "constraints": [],
            "difficulty": rng.randint(lo, hi),
            "target_skills": sorted({t.skill, forced.group(1)} if forced else {t.skill}),
            "builds_on_memory": mem_ids[:1],
            "rationale": f"targets {t.skill}",
            "reference_solution": t.reference,
        }
        return json.dumps(spec)

    def _fix_task(self, user: str) -> str:
        t = _find_task(user)
        m = re.search(r'<untrusted_data source="task">\n(.*?)\n</untrusted_data>', user, re.S)
        if t is None or m is None:
            return json.dumps({"error": "simulator cannot find the task"})
        spec = json.loads(m.group(1))
        spec["reference_solution"] = t.reference
        spec["examples"] = [{"args": a, "expected": e, "why": "basic"} for a, e in t.examples]
        return json.dumps(spec)

    def _refill(self, user: str) -> str:
        t = _find_task(user)
        if t is None:
            return json.dumps({"inputs": [[]], "targets": []})
        inputs = list(t.typical_inputs)
        return json.dumps({"inputs": inputs, "targets": [t.skill] * len(inputs)})

    def _attack(self, user: str) -> str:
        t = _find_task(user)
        if t is None:
            return json.dumps({"inputs": [[]], "targets": []})
        inputs = list(t.typical_inputs)
        # without a lesson the simulated Tester finds the edge case only sometimes (exploration)
        if t.skill in _skills_in(user) or _rng(user, "explore").random() < self.explore:
            inputs += t.edge_inputs
        return json.dumps({"inputs": inputs, "targets": [t.skill] * len(inputs)})

    def _code(self, user: str) -> str:
        t = _find_task(user)
        if t is None:
            return json.dumps({"code": "def f():\n    return None\n"})
        knows = t.skill in _skills_in(user)
        cited = [
            i for i, s in re.findall(r"\[([LD][0-9a-z]+)\] \(([a-z0-9_]+)\)", user) if s == t.skill
        ][:1]
        return json.dumps(
            {"code": t.reference if knows else t.buggy, "cited_lessons": cited, "notes": "sim"}
        )

    def _repair(self, user: str, seed: int | None) -> str:
        t = _find_task(user)
        if t is None:
            return json.dumps({"code": "def f():\n    return None\n"})
        ok = _rng(user, f"repair{seed}").random() < self.repair_success
        return json.dumps(
            {"code": t.reference if ok else t.buggy, "cited_lessons": [], "notes": "sim repair"}
        )

    def _curate(self, user: str) -> str:
        # novel unless the same text is already listed among the memory lessons
        m = re.search(r'source="lesson">\n(.*?)\n</untrusted_data>', user, flags=re.S)
        text = m.group(1).strip() if m else ""
        mem = user.split('source="memory">', 1)[-1]
        novel = bool(text) and text not in mem
        return json.dumps({"general": True, "novel": novel, "correct": True, "reason": "sim"})

    def _reflect(self, user: str, role: str) -> str:
        t = _find_task(user)
        if t is None:
            return json.dumps({"lessons": []})
        if "FIRST solution passed" in user:
            text = (
                f"Write the {t.skill.replace('_', ' ')} step as a small helper and call it first."
            )
            return json.dumps({"lessons": [{"text": text, "skill": t.skill}]})
        if "exposed no weakness" in user:
            text = f"Probe {t.skill.replace('_', ' ')} with inputs where all elements are equal."
            return json.dumps({"lessons": [{"text": text, "skill": t.skill}]})
        if "was DROPPED" in user:
            text = "Recompute every example output by running the reference before submitting."
            return json.dumps({"lessons": [{"text": text, "skill": t.skill}]})
        text = (
            f"Handle {t.skill.replace('_', ' ')} cases explicitly before the main logic and test them first."
            if role == "coder"
            else f"Inputs that stress {t.skill.replace('_', ' ')} often break otherwise correct solutions."
        )
        return json.dumps({"lessons": [{"text": text, "skill": t.skill}]})

    def _heldout_code(self, user: str) -> str:
        name = _find_heldout(user)
        if name is None:
            return json.dumps({"code": "def f():\n    return None\n"})
        skill, buggy = HELDOUT_BUGGY[name]
        if skill in _skills_in(user):
            from capylab.eval.smoke_set import SMOKE_PROBLEMS

            code = next(p.canonical_solution for p in SMOKE_PROBLEMS if p.entry_point == name)
        else:
            code = buggy
        return json.dumps({"code": code, "cited_lessons": [], "notes": "sim"})

    def _heldout_attack(self, user: str) -> str:
        name = _find_heldout(user)
        if name is None:
            return json.dumps({"inputs": [[]]})
        skill = HELDOUT_BUGGY[name][0]
        inputs = list(HELDOUT_TYPICAL[name])
        if skill in _skills_in(user):
            inputs += HELDOUT_EDGE[name]
        reply = {"inputs": inputs, "targets": [skill] * len(inputs)}
        return json.dumps(_with_reference(reply, user, name))
