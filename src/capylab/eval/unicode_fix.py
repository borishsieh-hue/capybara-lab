"""Repair look-alike punctuation that some models emit in code (e.g. U+2011 for "-").

GPT-OSS-20B sometimes writes ``n‑1`` with a non-breaking hyphen (U+2011) instead of the ASCII
minus, which makes the whole program a SyntaxError although the logic is fine. Only when the
code does not compile and contains such characters are they replaced by their ASCII forms; code
that compiles is never changed. The same rule applies to every role and condition.
"""

from __future__ import annotations

LOOKALIKES = {
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2012": "-",  # figure dash
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2212": "-",  # minus sign
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",  # no-break space
    "\u202f": " ",  # narrow no-break space
}
_TABLE = str.maketrans(LOOKALIKES)


def repair_lookalikes(code: str) -> tuple[str, bool]:
    """(code, repaired): ASCII replacements only if the code fails to compile because of them."""
    if not any(ch in code for ch in LOOKALIKES):
        return code, False
    try:
        compile(code, "<solution>", "exec")
        return code, False
    except SyntaxError:
        pass
    fixed = code.translate(_TABLE)
    try:
        compile(fixed, "<solution>", "exec")
    except SyntaxError:
        return code, False  # broken for another reason: leave it as it was
    return fixed, True
