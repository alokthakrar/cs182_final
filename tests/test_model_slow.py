"""Training and generation with the tiny random Qwen3.5 from TRL's test models.

These check plumbing, not quality: the tiny model outputs random tokens.
"""

import json

import pytest

from conftest import TINY_MODEL, read_jsonl, run_script

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def oracle_pairs(short_cases, tmp_path_factory):
    path = tmp_path_factory.mktemp("sft") / "oracle.jsonl"
    run_script("score.py", "--cases", short_cases / "train.jsonl", "--responses", "oracle", "--write-sft", path)
    return path


@pytest.mark.parametrize("model_id", [TINY_MODEL, "Qwen/Qwen3.5-4B"])
def test_loss_is_on_the_response_only(oracle_pairs, model_id):
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    from train_sft import to_dataset

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    rows, dataset = to_dataset([oracle_pairs])
    trainer = SFTTrainer(
        model=AutoModelForCausalLM.from_pretrained(TINY_MODEL),
        args=SFTConfig(output_dir="/tmp/unused", completion_only_loss=True, max_length=12288, report_to="none"),
        train_dataset=dataset.select(range(2)), processing_class=tokenizer,
        peft_config=LoraConfig(r=4, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    for k in range(2):
        example = trainer.train_dataset[k]
        trained = [t for t, label in zip(example["input_ids"], example["labels"]) if label != -100]
        assert tokenizer.decode(trained) == rows[k]["response"] + "<|im_end|>\n"
        prompt = tokenizer.decode(example["input_ids"][: len(example["input_ids"]) - len(trained)])
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": rows[k]["prompt"]}], add_generation_prompt=True,
            tokenize=False, enable_thinking=False,
        )
        # training sees the same prompt text that generation will use
        assert prompt == rendered


def test_train_generate_score_end_to_end(short_cases, oracle_pairs, tmp_path):
    adapter = tmp_path / "adapter"
    run_script("train_sft.py", "--model", TINY_MODEL, "--data", oracle_pairs, "--out", adapter,
               "--max-steps", 2, "--grad-accum", 1, "--max-length", 4096)
    record = json.loads((adapter / "run.json").read_text())
    assert record["pairs"] == len(read_jsonl(oracle_pairs))
    assert (adapter / "adapter_config.json").exists() and (adapter / "adapter_model.safetensors").exists()
    assert any("loss" in entry for entry in record["log_history"])

    heldout = short_cases / "heldout.jsonl"
    base, tuned = tmp_path / "base.jsonl", tmp_path / "sft.jsonl"
    run_script("generate.py", "--model", TINY_MODEL, "--cases", heldout, "--out", base, "--limit", 2, "--max-new-tokens", 8)
    run_script("generate.py", "--model", TINY_MODEL, "--adapter", adapter, "--cases", heldout, "--out", tuned,
               "--limit", 2, "--samples", 2, "--temperature", 0.8, "--max-new-tokens", 8)
    base_rows, tuned_rows = read_jsonl(base), read_jsonl(tuned)
    assert [(r["case_id"], r["sample"]) for r in base_rows] == [(c["case_id"], 0) for c in read_jsonl(heldout)[:2]]
    assert len(tuned_rows) == 4 and {r["sample"] for r in tuned_rows} == {0, 1}
    assert all(r["model"].endswith("+adapter") for r in tuned_rows)
    for row in base_rows + tuned_rows:
        assert 0 < row["completion_tokens"] <= 8 and row["prompt_tokens"] > 1000 and row["seconds"] > 0

    # rerunning resumes instead of duplicating attempts
    run_script("generate.py", "--model", TINY_MODEL, "--cases", heldout, "--out", base, "--limit", 2, "--max-new-tokens", 8)
    assert len(read_jsonl(base)) == 2

    out = run_script("score.py", "--cases", heldout, "--responses", "none", "oracle", base, tuned)
    assert next(line for line in out.splitlines() if line.startswith("sft")).split()[1] == "4"


def test_thinking_responses_open_the_think_block(short_cases, tmp_path):
    out = tmp_path / "think.jsonl"
    run_script("generate.py", "--model", TINY_MODEL, "--cases", short_cases / "heldout.jsonl", "--out", out,
               "--limit", 1, "--max-new-tokens", 8, "--thinking")
    row = read_jsonl(out)[0]
    assert row["thinking"] and row["response"].startswith("<think>\n")
