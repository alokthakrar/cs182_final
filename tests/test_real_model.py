"""Checks on a real Qwen3.5 checkpoint. Set QWEN_MODEL to pick one (default 0.8B).

    QWEN_MODEL=Qwen/Qwen3.5-4B pytest -m real_model -s
"""

import os

import pytest
import torch

from conftest import read_jsonl, run_script

pytestmark = pytest.mark.real_model
MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen3.5-0.8B")


@pytest.fixture(scope="module")
def loaded():
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        output_loading_info=True,
    )
    return model, info


def test_text_model_loads_every_language_weight(loaded):
    model, info = loaded
    assert type(model).__name__ == "Qwen3_5ForCausalLM"
    assert not info["missing_keys"], info["missing_keys"][:10]
    assert not info.get("mismatched_keys"), info["mismatched_keys"][:10]
    # only the vision tower and multi-token-prediction head are left out
    assert all(k.startswith(("model.visual", "mtp")) for k in info["unexpected_keys"]), info["unexpected_keys"][:10]


def test_lora_reaches_both_attention_kinds_and_gets_gradients(loaded):
    from peft import LoraConfig, get_peft_model

    model, _ = loaded
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules="all-linear", task_type="CAUSAL_LM"))
    wrapped = {name.split(".")[-1] for name, module in peft_model.named_modules() if hasattr(module, "lora_A")}
    print("LoRA targets:", sorted(wrapped))
    assert {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"} <= wrapped
    assert wrapped - {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}, \
        "no linear-attention projections were wrapped"
    ids = torch.randint(0, 1000, (1, 64))
    peft_model(input_ids=ids, labels=ids).loss.backward()
    grads = [p.grad for n, p in peft_model.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
    peft_model.unload()


def test_base_model_answers_one_case(short_cases, tmp_path):
    out = tmp_path / "base.jsonl"
    run_script("generate.py", "--model", MODEL, "--cases", short_cases / "heldout.jsonl", "--out", out,
               "--limit", 1, "--max-new-tokens", 256, timeout=3600)
    row = read_jsonl(out)[0]
    print("\nresponse:", row["response"][:400])
    print(run_script("score.py", "--cases", short_cases / "heldout.jsonl", "--responses", out))
    assert row["completion_tokens"] > 0
