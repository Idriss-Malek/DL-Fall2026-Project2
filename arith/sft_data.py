"""SFT examples: tokenization with the prompt masked out of the labels, and padding into batches."""
import torch

IGNORE = -100


def tokenize_example(tok, conversation, trace):
    """Token ids for prompt + trace + end-of-turn, with the prompt masked out of the labels."""
    prompt_text = tok.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tok(prompt_text + trace + tok.eos_token, add_special_tokens=False)["input_ids"]
    assert full_ids[:len(prompt_ids)] == prompt_ids, "prompt tokenization changed at the boundary"
    return {"input_ids": full_ids, "labels": [IGNORE] * len(prompt_ids) + full_ids[len(prompt_ids):]}


class PadCollator:
    """Right-pads a list of examples. Optional fields: "domain" (an int per example) and
    "reference_loss" (a float per label position, the loss of predicting that label)."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, examples):
        width = max(len(e["input_ids"]) for e in examples)

        def pad(seq, value):
            return list(seq) + [value] * (width - len(seq))
        batch = {
            "input_ids": torch.tensor([pad(e["input_ids"], self.pad_id) for e in examples]),
            "labels": torch.tensor([pad(e["labels"], IGNORE) for e in examples]),
            "attention_mask": torch.tensor([pad([1] * len(e["input_ids"]), 0) for e in examples]),
        }
        if "domain" in examples[0]:
            batch["domain"] = torch.tensor([e["domain"] for e in examples])
        if "reference_loss" in examples[0]:
            batch["reference_loss"] = torch.tensor([pad(e["reference_loss"], 0.0) for e in examples])
        return batch


def token_losses(model, batch):
    """Per-position cross-entropy [B, T-1] (zero where the label is ignored) and the label mask."""
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    targets = batch["labels"][:, 1:]
    loss = torch.nn.functional.cross_entropy(outputs.logits[:, :-1].float().transpose(1, 2), targets,
                                             ignore_index=IGNORE, reduction="none")
    return loss, targets != IGNORE, outputs
