"""Reference losses for RHO-LOSS and Rho-1 (arith/selection.py): every train example scored by the SFT
adapter trained on the other half of train, so no example is scored by a model that saw it.

Writes {question id: {"sequence_loss": summed token loss, "token_loss": [loss per label position]}},
where position i holds the loss of predicting label i (0 for prompt positions).

    python scripts/reference_losses.py --adapter-a runs/sft_fold_a/adapter --adapter-b runs/sft_fold_b/adapter \\
        --prompt cases_examples --trace-style hybrid --out results/reference_losses_hybrid.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arith.data import load_split  # noqa: E402
from arith.modeling import load_for_inference  # noqa: E402
from arith.prompts import get_prompt  # noqa: E402
from arith.sft_data import PadCollator, token_losses, tokenize_example  # noqa: E402
from arith.traces import build_trace  # noqa: E402

CHUNK = 8


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter-a", type=Path, required=True, help="adapter trained on train_fold_a")
    p.add_argument("--adapter-b", type=Path, required=True, help="adapter trained on train_fold_b")
    p.add_argument("--prompt", required=True)
    p.add_argument("--trace-style", required=True)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def score_fold(adapter, rows, build_prompt, trace_style):
    model, tok = load_for_inference(adapter)
    collator = PadCollator(tok.pad_token_id)
    scores = {}
    for start in range(0, len(rows), CHUNK):
        chunk = rows[start:start + CHUNK]
        examples = [tokenize_example(tok, build_prompt(r["expression"]),
                                     build_trace(r["expression"], r["answer"], trace_style)) for r in chunk]
        batch = {k: v.to(model.device) for k, v in collator(examples).items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            per_token, _, _ = token_losses(model, batch)
        for row, example, losses in zip(chunk, examples, per_token.float().cpu()):
            by_label = [0.0] + losses[:len(example["labels"]) - 1].tolist()
            scores[row["id"]] = {"sequence_loss": sum(by_label), "token_loss": by_label}
    del model
    torch.cuda.empty_cache()
    return scores


def main():
    args = parse_args()
    build_prompt = get_prompt(args.prompt)
    scores = {**score_fold(args.adapter_a, load_split("train_fold_b"), build_prompt, args.trace_style),
              **score_fold(args.adapter_b, load_split("train_fold_a"), build_prompt, args.trace_style)}
    assert len(scores) == len(load_split("train")), "every train question needs a reference loss"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores))
    total = sorted(s["sequence_loss"] for s in scores.values())
    print(f"wrote {args.out}: {len(scores)} questions, sequence loss median {total[len(total) // 2]:.3f}, "
          f"max {total[-1]:.3f}")


if __name__ == "__main__":
    main()
