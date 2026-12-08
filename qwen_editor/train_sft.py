"""LoRA SFT of a Qwen editor on verified prompt-response pairs.

Input is JSONL from `score.py --write-sft` ({"case_id", "prompt", "response"}) or
the chat rows in weight-space-distillation/multitask/outputs/train.jsonl.
Loss is on the response tokens only. The adapter, tokenizer and a run record
are saved to --out.

    python qwen_editor/train_sft.py --data sft/astra_verified.jsonl --out runs/sft-astra
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import read_jsonl  # noqa: E402


def as_pair(row):
    """Accept score.py pairs or multitask/score.py chat rows ({"id", "messages": [user, assistant]})."""
    if "messages" in row:
        user, assistant = row["messages"]
        assert user["role"] == "user" and assistant["role"] == "assistant"
        return {"case_id": row["id"], "prompt": user["content"], "response": assistant["content"]}
    return row


def to_dataset(paths):
    # Thinking stays off: the teacher's patches carry no reasoning, and in thinking
    # mode Qwen3.5's template renders the prompt differently alone than with an
    # answer after it, so loss would land on a stray </think> (tests/test_model_slow.py).
    rows = [as_pair(row) for path in paths for row in read_jsonl(path)]
    return rows, Dataset.from_list([
        {
            "prompt": [{"role": "user", "content": row["prompt"]}],
            "completion": [{"role": "assistant", "content": row["response"]}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for row in rows
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--data", nargs="+", required=True, help="verified pair files")
    parser.add_argument("--eval-data", nargs="*", default=[], help="optional pairs for eval loss")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, for smoke tests")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-steps", type=int, help="evaluate every N optimizer steps instead of every epoch")
    args = parser.parse_args()

    cuda = torch.cuda.is_available()
    rows, train = to_dataset(args.data)
    _, evaluation = to_dataset(args.eval_data) if args.eval_data else (None, None)
    print(f"{len(rows)} training pairs from {len({r['case_id'] for r in rows})} cases")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if cuda else torch.float32,
        attn_implementation="sdpa",
    )
    config = SFTConfig(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=cuda,
        max_length=args.max_length,
        completion_only_loss=True,
        logging_steps=1,
        save_strategy="no",
        eval_strategy=("steps" if args.eval_steps else "epoch") if evaluation is not None else "no",
        eval_steps=args.eval_steps,
        report_to="none",
        seed=args.seed,
    )
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules="all-linear", task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model, args=config, train_dataset=train, eval_dataset=evaluation,
        processing_class=tokenizer, peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    longest = max(len(ids) for ids in trainer.train_dataset["input_ids"])
    if longest > args.max_length:
        raise SystemExit(f"a training example has {longest} tokens, over --max-length {args.max_length}")

    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    record = {
        "base_model": args.model,
        "data": [str(p) for p in args.data],
        "pairs": len(rows),
        "cases": len({r["case_id"] for r in rows}),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_seconds": round(seconds, 1),
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "log_history": trainer.state.log_history,
    }
    (args.out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"saved adapter to {args.out} after {seconds:.0f} s")


if __name__ == "__main__":
    main()
