"""Fixed prompt templates.

A template is a function of the expression text only (never of the row id or difficulty), as the
competition rules require. All prompts except "cases_examples" use only the worked example printed
in the project handout, `(43 - 17) * 6`, which does not occur in any data split; "cases_examples"
and "cases_examples_mul" add one training-set example per template.
"""
from .official_reward import messages as starter_messages

_FORMAT_RULES = (
    "Solve the integer arithmetic expression step by step.\n"
    "Write exactly one operation per line, in the form: a op b = c\n"
    "Do the part in parentheses first, then multiplication, then addition and subtraction "
    "from left to right.\n"
    "After the steps, write one separate last line: FINAL: <integer>\n"
    "Write nothing after the FINAL line."
)

_HANDOUT_EXAMPLE = (
    "Example for (43 - 17) * 6:\n"
    "43 - 17 = 26\n"
    "26 * 6 = 156\n"
    "FINAL: 156"
)

_PARTIAL_PRODUCTS = (
    "Multiply in parts. To multiply by a one-digit number, split the other number into its tens "
    "and its ones, multiply each part, then add the two results. To multiply two two-digit "
    "numbers, multiply the first number by the tens of the second and by the ones of the second "
    "on separate lines, then add the two partial products."
)

STEPS_SYSTEM = f"{_FORMAT_RULES}\n\n{_HANDOUT_EXAMPLE}"
PARTIALS_SYSTEM = f"{_FORMAT_RULES}\n{_PARTIAL_PRODUCTS}\n\n{_HANDOUT_EXAMPLE}"

# Matches the SFT traces in arith/traces.py; the example is the handout's, written in that format.
WALKTHROUGH_SYSTEM = (
    "Solve the integer arithmetic expression step by step, one step per line.\n"
    "Do the part in parentheses first, then multiplication, then addition and subtraction "
    "from left to right.\n"
    "Multiply in parts: split the first number into tens and ones and add the two products. "
    "To multiply by a two-digit number, multiply by its ones and by its tens on separate lines, "
    "then add the two results.\n"
    "After the steps, write one separate last line: FINAL: <integer>\n"
    "Write nothing after the FINAL line.\n\n"
    "Example for (43 - 17) * 6:\n"
    "43 - 17 = 26\n"
    "26 * 6 = 120 + 36 = 156\n"
    "FINAL: 156"
)


def _with_system(system):
    def build(expression):
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Calculate {expression}"},
        ]
    return build


_SUB_RULE = "To subtract a two-digit number, subtract its tens first, then its ones.\n"
_ADD_RULE = "To add a three-digit number, add its hundreds first, then the rest.\n"
_FINAL_RULE = "After the steps, write one separate last line: FINAL: <integer>\n"
# Variants for the "mul_sub" and "mul_sub_add" trace styles (arith/traces.py).
WALKTHROUGH_SUB_SYSTEM = WALKTHROUGH_SYSTEM.replace(_FINAL_RULE, _SUB_RULE + _FINAL_RULE)
WALKTHROUGH_SUB_ADD_SYSTEM = WALKTHROUGH_SYSTEM.replace(_FINAL_RULE, _SUB_RULE + _ADD_RULE + _FINAL_RULE)


# Prompt variants that spell out the column algorithms for addition and subtraction. They keep the
# "mul" trace format (arith/traces.py), so the same SFT targets can be trained under each prompt.
_COLUMN_RULES = (
    "To add, line the numbers up by place value and add column by column from the right: ones, "
    "tens, hundreds, thousands. When a column adds up to 10 or more, write its last digit and carry "
    "1 to the next column.\n"
    "To subtract, line the numbers up the same way and subtract column by column from the right. "
    "When the top digit is smaller than the bottom digit, borrow: add 10 to the top digit and take "
    "1 from the next top digit to the left.\n"
)
_CHECK_RULE = (
    "Before writing the result of an addition or subtraction, check every carry and every borrow.\n"
)
WALKTHROUGH_COLUMNS_SYSTEM = WALKTHROUGH_SYSTEM.replace(_FINAL_RULE, _COLUMN_RULES + _FINAL_RULE)
WALKTHROUGH_CAREFUL_SYSTEM = WALKTHROUGH_SYSTEM.replace(_FINAL_RULE, _CHECK_RULE + _FINAL_RULE)

WALKTHROUGH_FULL_SYSTEM = (
    "Solve the integer arithmetic expression step by step, one step per line.\n"
    "Rules:\n"
    "1. Order: the part in parentheses first, then multiplication, then addition and subtraction "
    "from left to right.\n"
    "2. Multiply by a one-digit number: split the other number into tens and ones, multiply each "
    "part, then add: 26 * 6 = 120 + 36 = 156.\n"
    "3. Multiply by a multiple of ten such as 70: multiply by 7 and write one zero after the result.\n"
    "4. Multiply by a two-digit number such as 78: first write a * 78 = a * 70 + a * 8, then compute "
    "a * 8, then a * 70, then add the two results.\n"
    "5. Add column by column from the right (ones, tens, hundreds, thousands). When a column adds "
    "up to 10 or more, write its last digit and carry 1 to the next column.\n"
    "6. Subtract column by column from the right. When the top digit is smaller than the bottom "
    "digit, add 10 to it and take 1 from the next top digit to the left.\n"
    "7. Check every carry and every borrow before writing a result.\n"
    "After the steps, write one separate last line: FINAL: <integer>\n"
    "Write nothing after the FINAL line.\n\n"
    "Example for (43 - 17) * 6:\n"
    "43 - 17 = 26\n"
    "26 * 6 = 120 + 36 = 156\n"
    "FINAL: 156"
)

# Control: almost no instructions, only the output format and the handout example.
MINIMAL_SYSTEM = (
    "Solve step by step. End with one separate last line: FINAL: <integer>\n\n"
    "Example for (43 - 17) * 6:\n"
    "43 - 17 = 26\n"
    "26 * 6 = 120 + 36 = 156\n"
    "FINAL: 156"
)


# One case per dataset template, each describing exactly the "mul" trace steps (arith/traces.py).
# The cases use letters, not worked examples; the only example is the handout's.
CASES_SYSTEM = (
    "Solve the integer arithmetic expression step by step, one step per line.\n"
    "First find which of these six forms the expression has (A, B and C are two-digit numbers, "
    "d is a one-digit number), then write the steps for that form:\n"
    "1. A + B: one line, A + B = result.\n"
    "2. A - B: one line, A - B = result.\n"
    "3. A * d: split A into its tens and its ones, multiply each by d and add the two products: "
    "A * d = (tens of A) * d + (ones of A) * d = result.\n"
    "4. A + d * d: first the product d * d = p, then A + p = result.\n"
    "5. (A - B) * d: first A - B = r, then multiply r by d as in form 3.\n"
    "6. A * B - C: first write A * B = A * (tens of B) + A * (ones of B). Then multiply A by the "
    "ones of B, then by the tens of B, each on its own line as in form 3. Add the two products, "
    "then subtract C from the sum.\n"
    "After the steps, write one separate last line: FINAL: <integer>\n"
    "Write nothing after the FINAL line.\n\n"
    "Example for (43 - 17) * 6 (form 5):\n"
    "43 - 17 = 26\n"
    "26 * 6 = 120 + 36 = 156\n"
    "FINAL: 156"
)


# One case per template with a worked example from train.csv, written in the "hybrid" trace style
# (arith/traces.py): column-by-column additions and subtractions for the five short templates,
# the compact "mul" trace for a*b-c.
_CASE_EXAMPLES = [  # (form description, training expression, its train.csv label)
    ("A + B", "69 + 92", 161),                               # train_0003
    ("A - B", "40 - 36", 4),                                 # train_0004
    ("A * d", "19 * 7", 133),                                # train_0012
    ("A + d * d", "84 + 3 * 3", 93),                         # train_0034
    ("(A - B) * d", "(36 - 17) * 4", 76),                    # train_0019
    ("A * B - C", "44 * 66 - 77", 2827),                     # train_0086
]


_SHORT_FORMS_RULE = {  # how forms 1 to 5 are written in each trace style
    "hybrid": ("In forms 1 to 5, every addition and subtraction is worked column by column from the "
               "ones: write each column's digits with any carried 1; when a column borrows, add 10 to "
               "its top digit and subtract the borrowed 1 in the next column.\n"),
    "mul": ("In forms 1 to 5, write each addition and subtraction on one line; to multiply by a "
            "one-digit number, split the other number into tens and ones, multiply each part, then "
            "add the two products.\n"),
}
_FORM_6_RULE = ("In form 6, multiply A by the ones of B and by the tens of B, add the two products, "
                "then subtract C.\n")
_FINAL_LINES = "After the steps, write one separate last line: FINAL: <integer>\nWrite nothing after the FINAL line.\n\n"


def _cases_examples_system(style="hybrid"):
    """Six forms, each with a worked train.csv example written in `style` (few-shot)."""
    from .traces import build_trace
    cases = "\n\n".join(
        f"Form {i}, {form}. Example for {expression}:\n{build_trace(expression, answer, style)}"
        for i, (form, expression, answer) in enumerate(_CASE_EXAMPLES, start=1))
    return (
        "Solve the integer arithmetic expression step by step, one step per line.\n"
        "First find which of the six forms below the expression has (A, B and C are two-digit "
        "numbers, d is a one-digit number), then write the steps exactly as in that form's example.\n"
        f"{_SHORT_FORMS_RULE[style]}{_FORM_6_RULE}{_FINAL_LINES}{cases}"
    )


def _cases_handout_system(style="hybrid"):
    """The same rules with no training examples: only the handout example, written in `style`."""
    from .traces import build_trace
    return (
        "Solve the integer arithmetic expression step by step, one step per line.\n"
        "The expression has one of six forms (A, B and C are two-digit numbers, d is a one-digit "
        "number): 1. A + B, 2. A - B, 3. A * d, 4. A + d * d, 5. (A - B) * d, 6. A * B - C.\n"
        f"{_SHORT_FORMS_RULE[style]}{_FORM_6_RULE}{_FINAL_LINES}"
        f"Example for (43 - 17) * 6:\n{build_trace('(43 - 17) * 6', 156, style)}"
    )


PROMPTS = {
    "starter": starter_messages,
    "steps": _with_system(STEPS_SYSTEM),
    "partials": _with_system(PARTIALS_SYSTEM),
    "walkthrough": _with_system(WALKTHROUGH_SYSTEM),
    "walkthrough_sub": _with_system(WALKTHROUGH_SUB_SYSTEM),
    "walkthrough_sub_add": _with_system(WALKTHROUGH_SUB_ADD_SYSTEM),
    "walkthrough_columns": _with_system(WALKTHROUGH_COLUMNS_SYSTEM),
    "walkthrough_careful": _with_system(WALKTHROUGH_CAREFUL_SYSTEM),
    "walkthrough_full": _with_system(WALKTHROUGH_FULL_SYSTEM),
    "minimal": _with_system(MINIMAL_SYSTEM),
    "cases": _with_system(CASES_SYSTEM),
    "cases_examples": _with_system(_cases_examples_system("hybrid")),
    # Few-shot ablation: training examples in the mul style; the hybrid rules with only the
    # handout example (zero-shot with respect to training data).
    "cases_examples_mul": _with_system(_cases_examples_system("mul")),
    "cases_handout": _with_system(_cases_handout_system("hybrid")),
}


def get_prompt(name):
    if name not in PROMPTS:
        raise KeyError(f"Unknown prompt {name!r}; choose from {sorted(PROMPTS)}")
    return PROMPTS[name]
