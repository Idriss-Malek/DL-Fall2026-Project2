"""Classify where a wrong answer first goes wrong, against the reference trace (analysis only).

The completion's lines are compared in order with the reference lines from arith/traces.py. On the
first line that differs, the position of the first differing character decides the error type: each
reference line is cut into labeled parts (operands, partial products, columns, result), and a part
written in columns is checked column by column for a wrong carry or borrow, a misread digit, or a
wrong one-digit fact. A line whose shape differs from the reference (a skipped or invented step) is
a format error.

    classify("57 * 70 = 3500 + 490 = 4090 ...", "57 * 79 - 22", "hybrid") -> ("sum", "57 * 70 = ...")
"""
import re

from .official_reward import parse_answer
from .traces import trace_lines

# Reference line shapes and the label of each number group (None: a part written in columns).
_SHAPES = [
    (re.compile(r"(\d+) \* (\d+) = (\d+) \* (\d+) \+ (\d+) \* (\d+)"), ["plan"] * 6),
    (re.compile(r"(\d+) \* (\d+) = (\d+) \+ (\d+): (.+) = (\d+)"),
     ["copy", "copy", "product", "product", "add_columns", "assembly"]),
    (re.compile(r"(\d+) \* (\d+) = (\d+) \+ (\d+) = (\d+)"), ["copy", "copy", "product", "product", "sum"]),
    (re.compile(r"(\d+) \* (\d+) = (\d+)"), ["copy", "copy", "product"]),
    (re.compile(r"(\d+) \+ (\d+): (.+) = (\d+)"), ["copy", "copy", "add_columns", "assembly"]),
    (re.compile(r"(\d+) - (\d+): (.+) = (\d+)"), ["copy", "copy", "sub_columns", "assembly"]),
    (re.compile(r"(\d+) \+ (\d+) = (\d+)"), ["copy", "copy", "sum"]),
    (re.compile(r"(\d+) - (\d+) = (\d+)"), ["copy", "copy", "difference"]),
]

# Fine labels -> the coarse groups used in the report.
COARSE = {
    "carry": "carry or borrow", "borrow": "carry or borrow",
    "digit fact": "one-digit fact", "product": "multiplication fact",
    "sum": "sum or difference without columns", "difference": "sum or difference without columns",
    "copy": "copying", "digit lookup": "copying", "assembly": "copying", "final line": "copying",
    "format": "format or skipped step", "plan": "format or skipped step",
}
COARSE_ORDER = ["carry or borrow", "one-digit fact", "multiplication fact",
                "sum or difference without columns", "copying", "format or skipped step"]


def _shape(line):
    for pattern, labels in _SHAPES:
        match = pattern.fullmatch(line)
        if match:
            return pattern, labels, match
    return None, None, None


def _first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _operand_digits(match, column):
    """How many of the line's two operands have a digit in this column (counted from the ones)."""
    return sum(len(match.group(k)) > column for k in (1, 2))


def _column_terms(column):
    left, _, result = column.partition("=")
    return left, result


def _add_column_error(got, want, n_digits):
    got_left, got_result = _column_terms(got)
    want_left, want_result = _column_terms(want)
    got_terms, want_terms = got_left.split("+"), want_left.split("+")
    if got_terms[:n_digits] != want_terms[:n_digits]:
        return "digit lookup"
    if got_terms[n_digits:] != want_terms[n_digits:]:  # the carried 1, if any, follows the digits
        return "carry"
    return "digit fact" if got_result != want_result else "format"


def _sub_column_error(got, want):
    got_left, got_result = _column_terms(got)
    want_left, want_result = _column_terms(want)
    got_parts, want_parts = got_left.split("-"), want_left.split("-")
    if not all(p.isdigit() for p in got_parts) or len(got_parts) not in (2, 3):
        return "format"
    borrow_in = (len(got_parts) == 3, len(want_parts) == 3)
    borrow_out = (int(got_parts[0]) >= 10, int(want_parts[0]) >= 10)
    if borrow_in[0] != borrow_in[1] or borrow_out[0] != borrow_out[1]:
        return "borrow"
    if got_parts != want_parts:
        return "digit lookup"
    return "digit fact" if got_result != want_result else "format"


def _columns_error(kind, got_text, want_text, want_match):
    got, want = got_text.split(", "), want_text.split(", ")
    for column, (g, w) in enumerate(zip(got, want)):
        if g != w:
            if kind == "add_columns":
                return _add_column_error(g, w, _operand_digits(want_match, column))
            return _sub_column_error(g, w)
    # One side has an extra column: a carried column dropped or invented.
    extra = (want if len(want) > len(got) else got)[min(len(got), len(want)):]
    involves_carry = any("+1" in c or "-1-" in c for c in extra) or kind == "add_columns"
    return ("carry" if kind == "add_columns" else "borrow") if involves_carry else "format"


def classify_line(got, want):
    """Fine error label for a completion line `got` that differs from reference line `want`."""
    pattern, labels, want_match = _shape(want)
    got_match = pattern.fullmatch(got) if pattern else None
    if got_match is None:
        return "format"
    position = _first_difference(got, want)
    for group, label in enumerate(labels, start=1):
        if want_match.start(group) <= position < want_match.end(group) or (
                got_match.start(group) <= position < got_match.end(group)):
            if label.endswith("_columns"):
                return _columns_error(label, got_match.group(group), want_match.group(group), want_match)
            return label
    return "format"


def classify(completion, expression, answer, style="hybrid"):
    """(fine label, offending line) for a wrong completion; None for a correct one."""
    if parse_answer(completion) == answer:
        return None
    reference = trace_lines(expression, style)
    lines = [line.strip() for line in completion.strip().splitlines()]
    body = [line for line in lines if not line.upper().startswith("FINAL")]
    for i, want in enumerate(reference):
        if i >= len(body):
            return "format", lines[-1] if lines else ""
        if body[i] != want:
            return classify_line(body[i], want), body[i]
    if len(body) > len(reference):
        return "format", body[len(reference)]
    return "final line", lines[-1] if lines else ""
