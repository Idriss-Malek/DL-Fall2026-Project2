"""GRPO reward functions. All but "step_partial" only compare the parsed final answer with the label;
"step_partial" also checks the arithmetic of the written steps (training only, never at inference)."""
import ast
import functools
import operator

from .official_reward import INVALID, arithmetic_reward, parse_answer


def completion_texts(completions):
    # Conversational TRL datasets yield list-of-message completions.
    return [c[0]["content"] if isinstance(c, list) else c for c in completions]


def binary_reward(completions, answer, **kwargs):
    """1 for a correct final answer, 0 otherwise."""
    return [float(parse_answer(t) == int(a)) for t, a in zip(completion_texts(completions), answer)]


def invalid_penalty_reward(completions, answer, **kwargs):
    """1 correct, 0 valid-but-wrong, -0.5 missing/invalid FINAL line (always wrong at evaluation)."""
    rewards = []
    for text, gold in zip(completion_texts(completions), answer):
        pred = parse_answer(text)
        rewards.append(-0.5 if pred == INVALID else float(pred == int(gold)))
    return rewards


def with_prefix(reward_fn):
    """Score prefix + completion, for branched rollouts that sample only the end of an answer."""
    @functools.wraps(reward_fn)
    def scored(completions, answer, prefix, **kwargs):
        texts = [p + t for p, t in zip(prefix, completion_texts(completions))]
        return reward_fn(texts, answer, **kwargs)
    return scored


_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def _value(node):
    """Value of an integer expression built from + - * and parentheses; None for anything else."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _value(node.operand)
        return None if inner is None else -inner
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _value(node.left), _value(node.right)
        return None if left is None or right is None else _OPERATORS[type(node.op)](left, right)
    return None


def _segment_value(text):
    text = text.strip()
    if not text or len(text) > 40 or any(ch not in "0123456789+-*() " for ch in text):
        return None
    try:
        return _value(ast.parse(text, mode="eval").body)
    except SyntaxError:
        return None


def checked_steps(text):
    """(correct, checked) over the lines written as a chain of equal expressions, `a op b = c` or
    `a * b = x + y = z`: a line counts as correct when every part of the chain has the same value."""
    correct = checked = 0
    for line in text.splitlines():
        if line.strip().upper().startswith("FINAL") or "=" not in line:
            continue
        values = [_segment_value(part) for part in line.split("=")]
        if len(values) < 2 or any(v is None for v in values):
            continue
        checked += 1
        correct += len(set(values)) == 1
    return correct, checked


def step_partial_reward(completions, answer, **kwargs):
    """Starter reward with partial credit for wrong answers: 1 correct, 0 invalid, and for a valid
    wrong answer 0.1 + 0.4 x (share of its checkable steps that are arithmetically correct)."""
    rewards = []
    for text, gold in zip(completion_texts(completions), answer):
        pred = parse_answer(text)
        if pred == INVALID:
            rewards.append(0.0)
        elif pred == int(gold):
            rewards.append(1.0)
        else:
            correct, checked = checked_steps(text)
            rewards.append(0.1 + 0.4 * correct / checked if checked else 0.1)
    return rewards


REWARDS = {
    "starter": arithmetic_reward,  # 1.0 correct / 0.1 valid-but-wrong / 0.0 invalid
    "binary": binary_reward,
    "invalid_penalty": invalid_penalty_reward,
    "step_partial": step_partial_reward,  # starter + up to 0.4 for correct steps in a wrong answer
}
