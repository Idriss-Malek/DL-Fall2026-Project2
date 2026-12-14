"""Branched GRPO rollouts: continuations sampled from points just before the risky steps.

On training questions the policy almost always reproduces the reference trace, and its rare
mistakes happen at a few kinds of decisions. Instead of sampling whole answers, each training row
is a (question, prefix) pair: the reference trace (arith/traces.py) cut just before a risky
decision. The model samples only the rest of the answer from there, and the official reward scores
prefix + continuation. Every sample in a group shares the prefix, so the group baseline stays valid,
and every scored continuation is the policy's own (no injected answers). Continuations are short, so
many more samples reach the risky decisions for the same compute.

Cut points (risky decisions) in the trace styles:
  - the start of the answer, before the split line of a*b-c (15 * 15 = 15 * 10 + 15 * 5);
  - right after every "=": the partial products of a multiplication, the result of a split
    multiplication, of a sum of partial products, of a subtraction, and of every column in
    spelled-out column arithmetic (9+2=11);
  - right after ": " and ", ": the start of each column, where a carry or borrow must be applied
    (12-3=9 instead of 2-3).
The FINAL line only copies the last result and gets no cut point.
"""
import re

from .traces import build_trace

_CUT = re.compile(r"=\s?|: |, ")


def cut_points(trace):
    """Character offsets in `trace` where a continuation starts (0 = the whole answer)."""
    body_end = trace.rindex("\nFINAL")
    return [0] + [m.end() for m in _CUT.finditer(trace, 0, body_end)]


def branch_rows(rows, build_prompt, tokenizer, style):
    """One GRPO prompt per (training question, cut point): the chat prompt followed by the prefix."""
    out = []
    for row in rows:
        trace = build_trace(row["expression"], row["answer"], style)
        head = tokenizer.apply_chat_template(build_prompt(row["expression"]), tokenize=False,
                                             add_generation_prompt=True)
        for cut in cut_points(trace):
            out.append({"prompt": head + trace[:cut], "prefix": trace[:cut], "answer": row["answer"],
                        "template": row["template"], "expression": row["expression"]})
    return out
