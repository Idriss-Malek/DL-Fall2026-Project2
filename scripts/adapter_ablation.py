"""Where does the learned arithmetic live? Ablate parts of a trained LoRA adapter at inference.

Two kinds of edits, each scored on validation:
  * off:    the chosen LoRA modules are switched off (their B matrices set to zero), so those layers
            fall back to the base model. Greedy accuracy shows which modules the skill depends on.
  * revert: the chosen modules get the weights of a reference adapter (the SFT adapter the final
            model was trained from), undoing only the GRPO change there. Scored by greedy accuracy
            and by the sampled error rate (8 samples at T = 1.0), which is more sensitive.
            Needs --reference; without it only the "off" edits run.
Also writes, per module type and layer block, the size of the weight change each stage made:
||dW|| with dW = B A * scaling, for the SFT adapter, the final adapter and their difference.

    python scripts/adapter_ablation.py --adapter runs/X_cont/checkpoints/step_75 \
        --reference runs/full_sft_X/adapter --prompt cases_examples --out results/adapter_ablation/seed42.json
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arith.data import load_split  # noqa: E402
from arith.metrics import score  # noqa: E402
from arith.modeling import ATTENTION, MLP, generate, greedy_config, load_for_inference, sampling_config  # noqa: E402
from arith.official_reward import parse_answer  # noqa: E402
from arith.prompts import get_prompt  # noqa: E402

ADAPTER_NAME = "default"
N_LAYERS = 24
BLOCKS = {"layers 0-7": range(0, 8), "layers 8-15": range(8, 16), "layers 16-23": range(16, 24)}
HALVES = {"layers 0-11": range(0, 12), "layers 12-23": range(12, 24)}


def module_groups():
    """Named predicates on (layer, module type) that select the modules an edit applies to."""
    groups = {"all": lambda layer, kind: True,
              "attention": lambda layer, kind: kind in ATTENTION,
              "MLP": lambda layer, kind: kind in MLP}
    for kind in ATTENTION + MLP:
        groups[kind] = lambda layer, kind_, k=kind: kind_ == k
    for name, layers in {**BLOCKS, **HALVES}.items():
        groups[name] = lambda layer, kind, layers=layers: layer in layers
    return groups


OFF_CONFIGS = ["attention", "MLP", *ATTENTION, *MLP, *BLOCKS]
REVERT_CONFIGS = ["all", "attention", "MLP", *HALVES]


def lora_modules(model):
    """{(layer, module type): LoRA layer} for every adapted linear layer."""
    found = {}
    for name, module in model.named_modules():
        match = re.search(r"layers\.(\d+)\.\w+\.(\w+_proj)$", name)
        if match and hasattr(module, "lora_A") and ADAPTER_NAME in module.lora_A:
            found[int(match.group(1)), match.group(2)] = (name, module)
    return found


def reference_weights(path, modules):
    tensors = load_file(str(path / "adapter_model.safetensors"))
    weights = {}
    for key, (name, _) in modules.items():
        weights[key] = (tensors[f"{name}.lora_A.weight"], tensors[f"{name}.lora_B.weight"])
    return weights


def current_weights(modules):
    return {key: (m.lora_A[ADAPTER_NAME].weight.detach().clone(), m.lora_B[ADAPTER_NAME].weight.detach().clone())
            for key, (_, m) in modules.items()}


def set_weights(modules, weights):
    for key, (_, m) in modules.items():
        a, b = weights[key]
        m.lora_A[ADAPTER_NAME].weight.data.copy_(a)
        m.lora_B[ADAPTER_NAME].weight.data.copy_(b)


def edited(final, reference, selected, kind):
    """Final weights with the selected modules switched off ("off") or set to the reference ("revert")."""
    out = dict(final)
    for key in final:
        if selected(*key):
            a, b = final[key]
            out[key] = (a, torch.zeros_like(b)) if kind == "off" else reference[key]
    return out


def delta_norms(modules, final, reference):
    """Frobenius norms of B A * scaling per module type and per layer block, summed in quadrature."""
    sums = defaultdict(lambda: [0.0, 0.0, 0.0])
    for key, (_, m) in modules.items():
        scale = m.scaling[ADAPTER_NAME]
        deltas = []
        for a, b in (reference[key], final[key]):
            deltas.append(scale * b.float().cuda() @ a.float().cuda())
        values = (deltas[0].norm() ** 2, deltas[1].norm() ** 2, (deltas[1] - deltas[0]).norm() ** 2)
        block = next(name for name, layers in BLOCKS.items() if key[0] in layers)
        for group in (key[1], block, "all"):
            for i, v in enumerate(values):
                sums[group][i] += v.item()
    return {group: {"sft": s ** 0.5, "final": f ** 0.5, "grpo_change": c ** 0.5}
            for group, (s, f, c) in sums.items()}


def greedy_accuracy(model, tok, rows, prompts):
    generations = generate(model, tok, prompts, greedy_config(tok, model), batch_size=64)
    metrics = score(rows, generations)
    wrong = [g["id"] for g in generations if not g["correct"]]
    return {key: m["accuracy"] for key, m in metrics.items()}, wrong


def sampled_error(model, tok, rows, prompts, samples, seed):
    torch.manual_seed(seed)  # the same random stream for every edit (paired comparison)
    generations = generate(model, tok, [p for p in prompts for _ in range(samples)],
                           sampling_config(tok, model, 1.0), batch_size=256)
    per_template, per_question = defaultdict(list), {}
    for i, row in enumerate(rows):
        group = generations[i * samples:(i + 1) * samples]
        n_wrong = sum(parse_answer(g["completion"]) != row["answer"] for g in group)
        per_question[row["id"]] = n_wrong
        per_template["all"].append(n_wrong)
        per_template[row["template"]].append(n_wrong)
    return {key: sum(v) / (len(v) * samples) for key, v in per_template.items()}, per_question


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", type=Path, required=True, help="the trained (final) adapter")
    p.add_argument("--reference", type=Path,
                   help="adapter it was trained from (e.g. SFT); needed for the revert edits and the weight-change norms")
    p.add_argument("--prompt", default="cases_examples")
    p.add_argument("--split", default="validation")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    model, tok = load_for_inference(args.adapter)
    modules = lora_modules(model)
    assert len(modules) == N_LAYERS * len(ATTENTION + MLP), f"found {len(modules)} LoRA modules"
    final = current_weights(modules)
    reference = reference_weights(args.reference, modules) if args.reference else None
    rows = load_split(args.split)
    build_prompt = get_prompt(args.prompt)
    prompts = [build_prompt(r["expression"]) for r in rows]
    groups = module_groups()

    result = {"adapter": str(args.adapter), "reference": args.reference and str(args.reference), "split": args.split,
              "samples": args.samples, "weight_change": delta_norms(modules, final, reference) if reference else {},
              "greedy": {}, "sampled": {}, "greedy_wrong": {}, "sampled_wrong_per_question": {}}
    edits = [("final", final, True)]
    edits += [(f"off: {g}", edited(final, reference, groups[g], "off"), False) for g in OFF_CONFIGS]
    if reference:
        edits += [(f"revert: {g}", edited(final, reference, groups[g], "revert"), True) for g in REVERT_CONFIGS]
    for name, weights, sampled in edits:
        start = time.monotonic()
        set_weights(modules, weights)
        result["greedy"][name], result["greedy_wrong"][name] = greedy_accuracy(model, tok, rows, prompts)
        line = f"{name:<22} greedy {result['greedy'][name]['all']:6.1%}"
        if sampled:
            result["sampled"][name], result["sampled_wrong_per_question"][name] = sampled_error(
                model, tok, rows, prompts, args.samples, args.seed)
            line += f"  sampled error {result['sampled'][name]['all']:5.2%}"
        print(f"{line}  ({time.monotonic() - start:.0f}s)", flush=True)
    set_weights(modules, final)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    if result["weight_change"]:
        print("weight change (Frobenius norm of B A * scaling):")
    for group, norms in result["weight_change"].items():
        print(f"  {group:>12}: SFT {norms['sft']:7.3f}  final {norms['final']:7.3f}  "
              f"GRPO change {norms['grpo_change']:6.3f} ({norms['grpo_change'] / norms['sft']:.1%})")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
