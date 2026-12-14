"""Print the trainable-parameter count of every LoRA layout (all must be <= 1,000,000)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peft import get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from arith.modeling import LORA_LAYOUTS, MODEL_ID, PARAM_CAP, count_trainable, lora_config  # noqa: E402

for layout in LORA_LAYOUTS:
    model = get_peft_model(AutoModelForCausalLM.from_pretrained(MODEL_ID), lora_config(layout))
    n = count_trainable(model)
    print(f"{layout:>14}: {n:>9,} trainable parameters  {'OK' if n <= PARAM_CAP else 'OVER CAP'}")
