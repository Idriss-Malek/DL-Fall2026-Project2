"""Script-generated reasoning traces for SFT.

Additions and subtractions are one line each. Multiplications follow the standard algorithm:
the first factor is split into tens and ones, and a two-digit multiplier is handled one digit at a
time (ones, then tens) before the partial products are added:

    66 * 78 - 26
    66 * 78 = 66 * 70 + 66 * 8
    66 * 8 = 480 + 48 = 528
    66 * 70 = 4200 + 420 = 4620
    4620 + 528 = 5148
    5148 - 26 = 5122
    FINAL: 5122

Further styles target the steps that still fail most often (long borrows and carries):

    "mul_sub":     as above, but the final subtraction subtracts the tens, then the ones:
                   5148 - 26 = 5128 - 6 = 5122
    "mul_sub_add": no plan line ("66 * 78 = 66 * 70 + 66 * 8"); the final subtraction is split as in
                   "mul_sub" and the sum of the partial products adds the hundreds, then the rest:
                   4620 + 528 = 5120 + 28 = 5148
    "mul_round":   as "mul", but the final subtraction first steps to the round hundreds of the
                   product, so a borrow from the hundreds is written out:
                   5148 - 26 = 5100 + 22 = 5122        7566 - 68 = 7500 - 2 = 7498
    "column":      as "mul", but every addition and subtraction line (all templates) is worked
                   column by column from the ones, so each step is a single-digit fact. Additions
                   list the column sums (a sum of 10 or more carries 1 into the next column);
                   subtractions list each column as top-bottom, with 10 added to the top when it
                   borrows (the next top digit is then written one smaller). Columns stop once the
                   shorter number is used up and nothing is carried or borrowed; the remaining
                   digits are copied. For a*b-c the plan line is dropped to stay under 128 tokens:
                   66 * 8 = 480 + 48 = 528
                   66 * 70 = 4200 + 420 = 4620
                   4620 + 528: 8 4 11 5 = 5148
                   5148 - 26: 8-6 4-2 = 5122
                   (and 7566 - 68: 16-8 15-6 4-0 = 7498)
    "column_labeled": as "column", but each subtraction column also states its result digit
                   (16-8=8), so the answer is assembled by copying digits; the last step's result is
                   written only once, on the FINAL line, which has no space after the colon:
                   66 * 8 = 480 + 48 = 528
                   66 * 70 = 4200 + 420 = 4620
                   4620 + 528: 8 4 11 5 = 5148
                   5148 - 26: 8-6=2 4-2=2
                   FINAL:5122
    "hybrid":      a*b-c (the longest template) keeps the "mul" trace unchanged; the other five
                   templates are short, so their additions and subtractions, including the sums
                   inside a multiplication, are spelled out column by column with every operand,
                   carry and borrow written:
                   69 + 92: 9+2=11, 6+9+1=16 = 161
                   93 - 47: 13-7=6, 9-1-4=4 = 46
                   47 * 4 = 160 + 28: 0+8=8, 6+2=8 = 188

Traces are only built for training questions and only used as SFT targets; nothing here runs at
inference time.
"""
import re

from .data import template_of


def _mul_split(a, m):
    """`a * m` with `a` split into tens and ones (`m` is a digit or a digit times ten)."""
    tens, ones = a // 10 * 10, a % 10
    if tens == 0 or ones == 0:
        return f"{a} * {m} = {a * m}"
    return f"{a} * {m} = {tens * m} + {ones * m} = {a * m}"


def _mul_two_digit(a, b):
    """Lines for `a * b` where `b` has two digits: multiply by the ones, by the tens, then add."""
    b_tens, b_ones = b // 10 * 10, b % 10
    if b_ones == 0:
        return [_mul_split(a, b_tens)]
    return [
        f"{a} * {b} = {a} * {b_tens} + {a} * {b_ones}",
        _mul_split(a, b_ones),
        _mul_split(a, b_tens),
        f"{a * b_tens} + {a * b_ones} = {a * b}",
    ]


TRACE_STYLES = ("mul", "mul_sub", "mul_sub_add", "mul_round", "column", "column_labeled", "hybrid")
_COLUMN_STYLES = ("column", "column_labeled")


def _column_add(x, y):
    """`x + y` column by column from the ones: each column's sum, carries included."""
    xs, ys = str(x)[::-1], str(y)[::-1]
    shorter = min(len(xs), len(ys))
    columns, carry = [], 0
    for i in range(max(len(xs), len(ys))):
        if i >= shorter and not carry:
            break
        total = (int(xs[i]) if i < len(xs) else 0) + (int(ys[i]) if i < len(ys) else 0) + carry
        columns.append(str(total))
        carry = total // 10
    if carry:
        columns.append("1")
    return f"{x} + {y}: {' '.join(columns)} = {x + y}"


def _column_sub(x, y, show_digits=False):
    """`x - y` (x >= y >= 0) column by column from the ones, borrows written out."""
    xs, ys = str(x)[::-1], str(y)[::-1]
    columns, borrow = [], 0
    for i, digit in enumerate(xs):
        if i >= len(ys) and not borrow:
            break
        top, bottom = int(digit) - borrow, int(ys[i]) if i < len(ys) else 0
        borrow = int(top < bottom)
        top += 10 * borrow
        columns.append(f"{top}-{bottom}={top - bottom}" if show_digits else f"{top}-{bottom}")
    return f"{x} - {y}: {' '.join(columns)} = {x - y}"


def _spelled_columns_add(x, y):
    """Columns of `x + y` from the ones, each as `digit+digit(+1 carried)=sum`."""
    xs, ys = str(x)[::-1], str(y)[::-1]
    shorter = min(len(xs), len(ys))
    columns, carry = [], 0
    for i in range(max(len(xs), len(ys))):
        if i >= shorter and not carry:
            break
        terms = [d for d in (xs[i] if i < len(xs) else None, ys[i] if i < len(ys) else None) if d]
        total = sum(map(int, terms)) + carry
        columns.append("+".join(terms + ["1"] * carry) + f"={total}")
        carry = total // 10
    return ", ".join(columns)


def _spelled_columns_sub(x, y):
    """Columns of `x - y` (x >= y) from the ones: 10 added to a top digit that borrows, and the
    borrowed 1 subtracted in the next column (`13-7=6, 9-1-4=4`)."""
    xs, ys = str(x)[::-1], str(y)[::-1]
    columns, borrow = [], 0
    for i, digit in enumerate(xs):
        if i >= len(ys) and not borrow:
            break
        top, bottom = int(digit), int(ys[i]) if i < len(ys) else 0
        borrow_out = int(top - borrow < bottom)
        top_text = str(top + 10 * borrow_out) + ("-1" if borrow else "")
        columns.append(f"{top_text}-{bottom}={top + 10 * borrow_out - borrow - bottom}")
        borrow = borrow_out
    return ", ".join(columns)


def _spelled_add(x, y):
    return f"{x} + {y}: {_spelled_columns_add(x, y)} = {x + y}"


def _spelled_sub(x, y):
    return f"{x} - {y}: {_spelled_columns_sub(x, y)} = {x - y}"


def _spelled_mul_split(a, m):
    """`_mul_split` with the sum of the two partial products spelled out by columns."""
    tens, ones = a // 10 * 10, a % 10
    if tens == 0 or ones == 0:
        return f"{a} * {m} = {a * m}"
    return f"{a} * {m} = {tens * m} + {ones * m}: {_spelled_columns_add(tens * m, ones * m)} = {a * m}"


def _hybrid_lines(template, nums):
    """Spelled-out column arithmetic for the five short templates (a*b-c keeps the mul trace)."""
    if template == "a+b":
        return [_spelled_add(*nums)]
    if template == "a-b":
        return [_spelled_sub(*nums)]
    if template == "a*d":
        return [_spelled_mul_split(*nums)]
    if template == "a+d*d":
        a, d1, d2 = nums
        return [_spelled_mul_split(d1, d2), _spelled_add(a, d1 * d2)]
    if template == "(a-b)*d":
        a, b, d = nums
        return [_spelled_sub(a, b), _spelled_mul_split(a - b, d)]
    raise ValueError(f"no hybrid rule for template {template!r}")


def _add_line(x, y, style):
    return _column_add(x, y) if style in _COLUMN_STYLES else f"{x} + {y} = {x + y}"


def _sub_line(x, y, style):
    if style in _COLUMN_STYLES:
        return _column_sub(x, y, show_digits=style == "column_labeled")
    return f"{x} - {y} = {x - y}"


def _sub_tens_then_ones(x, c):
    tens, ones = c // 10 * 10, c % 10
    if tens == 0 or ones == 0:
        return f"{x} - {c} = {x - c}"
    return f"{x} - {c} = {x - tens} - {ones} = {x - c}"


def _sub_via_round_hundreds(x, c):
    """`x - c` (c < 100) through the round hundreds of x, which makes any borrow explicit."""
    hundreds, low = x // 100 * 100, x % 100
    if low == 0 or low == c:
        return f"{x} - {c} = {x - c}"
    if low > c:
        return f"{x} - {c} = {hundreds} + {low - c} = {x - c}"
    return f"{x} - {c} = {hundreds} - {c - low} = {x - c}"


def _add_hundreds_then_rest(p, q):
    hundreds, rest = q // 100 * 100, q % 100
    if hundreds == 0 or rest == 0:
        return f"{p} + {q} = {p + q}"
    return f"{p} + {q} = {p + hundreds} + {rest} = {p + q}"


def _a_times_b_minus_c(a, b, c, style):
    lines = _mul_two_digit(a, b)
    if style in _COLUMN_STYLES:
        if b % 10:  # drop the plan line (to stay under 128 tokens); column-add the partial products
            lines = [*lines[1:-1], _column_add(a * (b // 10 * 10), a * (b % 10))]
        return [*lines, _sub_line(a * b, c, style)]
    if style == "mul":
        return [*lines, f"{a * b} - {c} = {a * b - c}"]
    if style == "mul_round":
        return [*lines, _sub_via_round_hundreds(a * b, c)]
    if style == "mul_sub_add" and b % 10:
        # Drop the plan line (lines[0]) and split the sum of the partial products (lines[-1]).
        b_tens, b_ones = b // 10 * 10, b % 10
        lines = [*lines[1:-1], _add_hundreds_then_rest(a * b_tens, a * b_ones)]
    return [*lines, _sub_tens_then_ones(a * b, c)]


def trace_lines(expression, style="mul"):
    """Reasoning lines (without the FINAL line) for one of the six dataset templates."""
    lines = _template_lines(expression, style)
    if style == "column_labeled":  # the last result is written once, on the FINAL line
        lines[-1] = lines[-1].rsplit(" = ", 1)[0]
    return lines


def _template_lines(expression, style):
    nums = [int(x) for x in re.findall(r"\d+", expression)]
    template = template_of(expression)
    if style == "hybrid":
        if template != "a*b-c":
            return _hybrid_lines(template, nums)
        style = "mul"
    if template == "a+b":
        a, b = nums
        return [_add_line(a, b, style)]
    if template == "a-b":
        a, b = nums
        return [_sub_line(a, b, style)]
    if template == "a*d":
        a, d = nums
        return [_mul_split(a, d)]
    if template == "a+d*d":
        a, d1, d2 = nums
        return [_mul_split(d1, d2), _add_line(a, d1 * d2, style)]
    if template == "(a-b)*d":
        a, b, d = nums
        return [_sub_line(a, b, style), _mul_split(a - b, d)]
    if template == "a*b-c":
        a, b, c = nums
        return _a_times_b_minus_c(a, b, c, style)
    raise ValueError(f"no trace rule for {expression!r}")


def build_trace(expression, answer, style="mul"):
    """Full SFT target; the FINAL value is the provided training label."""
    if style not in TRACE_STYLES:
        raise ValueError(f"unknown trace style {style!r}; choose from {TRACE_STYLES}")
    final = f"FINAL:{answer}" if style == "column_labeled" else f"FINAL: {answer}"
    return "\n".join([*trace_lines(expression, style), final])
