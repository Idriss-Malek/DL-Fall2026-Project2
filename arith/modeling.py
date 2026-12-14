"""Base model loading, LoRA layouts, and deterministic generation."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_CAP = 1_000_000
MAX_NEW_TOKENS = 128  # competition limit at inference

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]

# Trainable-parameter counts (24 layers, hidden 896, kv dim 128, MLP 4864) are asserted at runtime.
LORA_LAYOUTS = {
    # Starter configuration: rank 8 on q/v, alpha = 2r.  540,672 parameters.
    "starter_qv_r8": dict(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]),
    # All linear layers at rank 1.  549,888 parameters.
    "all_r1": dict(r=1, lora_alpha=32, target_modules=ATTENTION + MLP),
    # Attention rank 1, MLP rank 2.  964,608 parameters.
    "attn1_mlp2": dict(r=1, lora_alpha=32, target_modules=ATTENTION + MLP,
                       rank_pattern={name: 2 for name in MLP}),
    # Ablations of the attn1_mlp2 scaling (alpha / r) and of the placement under the same cap.
    "attn1_mlp2_a16": dict(r=1, lora_alpha=16, target_modules=ATTENTION + MLP,
                           rank_pattern={name: 2 for name in MLP}),
    "attn1_mlp2_a64": dict(r=1, lora_alpha=64, target_modules=ATTENTION + MLP,
                           rank_pattern={name: 2 for name in MLP}),
    # Attention only, rank 7 on q/k/v/o.  946,176 parameters.
    "attn_r7": dict(r=7, lora_alpha=32, target_modules=ATTENTION),
    # MLP only, rank 2 on gate/up/down.  829,440 parameters.
    "mlp_r2": dict(r=2, lora_alpha=32, target_modules=MLP),
    # Attention only at attn1_mlp2's attention rank and scale (the MLP budget is not reused).  135,168.
    "attn_r1": dict(r=1, lora_alpha=32, target_modules=ATTENTION),
    # attn1_mlp2 with doubled ranks on half of the 24 layers: the same 964,608 parameters, and alpha 64
    # keeps each module's scale alpha / r equal to attn1_mlp2's (32 on attention, 16 on MLP).
    "first12_attn2_mlp4": dict(r=2, lora_alpha=64, target_modules=ATTENTION + MLP,
                               rank_pattern={name: 4 for name in MLP}, layers_to_transform=list(range(12))),
    "last12_attn2_mlp4": dict(r=2, lora_alpha=64, target_modules=ATTENTION + MLP,
                              rank_pattern={name: 4 for name in MLP}, layers_to_transform=list(range(12, 24))),
    # Variants of LoRA on all seven projection types in every layer (PEFT implementations).
    # DoRA (Liu et al., 2024): all_r1 plus a trainable magnitude per output feature.  854,016.
    "all_r1_dora": dict(r=1, lora_alpha=32, target_modules=ATTENTION + MLP, use_dora=True),
    # VeRA (Kopiczko et al., 2024): frozen random rank-1024 matrices shared by all layers; only the
    # scaling vectors are trained (1,024 + d_out per projection).  476,160.
    "vera_r1024": dict(peft_type="vera", r=1024, target_modules=ATTENTION + MLP),
    # (IA)^3 (Liu et al., 2022): a trained scale on each projection's output, and on down_proj's input
    # (the MLP activation).  399,360.
    "ia3_all": dict(peft_type="ia3", target_modules=ATTENTION + MLP, feedforward_modules=["down_proj"]),
}


def model_dtype():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=model_dtype(), attn_implementation="sdpa").to("cuda")
    return model, load_tokenizer()


def load_for_inference(adapter=None):
    model, tok = load_base()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model, tok


def lora_config(layout):
    """The PEFT config of a layout: LoRA unless the layout names another `peft_type`."""
    settings = dict(LORA_LAYOUTS[layout])
    peft_type = settings.pop("peft_type", "lora")
    if peft_type == "lora":
        from peft import LoraConfig
        return LoraConfig(task_type="CAUSAL_LM", lora_dropout=0.0, bias="none", **settings)
    if peft_type == "vera":
        from peft import VeraConfig
        return VeraConfig(task_type="CAUSAL_LM", vera_dropout=0.0, bias="none", **settings)
    if peft_type == "ia3":
        from peft import IA3Config
        return IA3Config(task_type="CAUSAL_LM", **settings)
    raise ValueError(f"unknown peft_type {peft_type!r} in layout {layout!r}")


def freeze_lora_A(model):
    """LoRA-FA (Zhang et al., 2023): keep every A matrix at its random initialization."""
    for name, param in model.named_parameters():
        if "lora_A" in name:
            param.requires_grad_(False)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def greedy_config(tok, model, max_new_tokens=MAX_NEW_TOKENS, repetition_penalty=1.0):
    """Pure greedy decoding.

    Built explicitly so nothing is inherited from the checkpoint's generation_config.json, which sets
    sampling defaults and repetition_penalty=1.1 (a penalty on re-using digits already in the text).
    """
    return GenerationConfig(
        do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
        pad_token_id=tok.pad_token_id, eos_token_id=model.generation_config.eos_token_id)


def sampling_config(tok, model, temperature, max_new_tokens=MAX_NEW_TOKENS):
    return GenerationConfig(
        do_sample=True, temperature=temperature, top_p=1.0, top_k=None, max_new_tokens=max_new_tokens,
        repetition_penalty=1.0, pad_token_id=tok.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id)


@torch.inference_mode()
def generate(model, tok, conversations, generation_config, batch_size=64):
    """Generate one completion per conversation, keeping input order.

    Returns a list of dicts with the decoded text, the number of generated tokens, and whether
    generation stopped on an end-of-sequence token (False means it hit max_new_tokens).
    """
    eos_ids = generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    outputs = []
    for start in range(0, len(conversations), batch_size):
        batch = conversations[start:start + batch_size]
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        ids = model.generate(**inputs, generation_config=generation_config, use_cache=True)
        new_ids = ids[:, inputs["input_ids"].shape[1]:].tolist()
        for seq in new_ids:
            finished = any(t in eos_ids for t in seq)
            n_tokens = next((i for i, t in enumerate(seq) if t in eos_ids), len(seq))
            outputs.append({
                "completion": tok.decode(seq[:n_tokens], skip_special_tokens=True),
                "n_tokens": n_tokens,
                "finished": finished,
            })
    return outputs
