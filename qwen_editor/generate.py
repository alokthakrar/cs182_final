"""Run a Qwen editor (base, or base plus a LoRA adapter) on cases.

Writes one JSONL row per attempt with the raw response, token counts and
seconds, ready for score.py. The same prompts go to base and fine-tuned runs.

    python qwen_editor/generate.py --cases cases/heldout.jsonl --out runs/base.jsonl
    python qwen_editor/generate.py --cases cases/heldout.jsonl --adapter runs/sft-astra --out runs/sft.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import read_jsonl  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter folder from train_sft.py")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1, help="attempts per case")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 means greedy")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--thinking", action="store_true", help="let the model think before answering")
    parser.add_argument("--limit", type=int, help="only the first N cases")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.samples > 1 and args.temperature == 0:
        raise SystemExit("--samples above 1 needs --temperature above 0")

    cuda = torch.cuda.is_available()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter or args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if cuda else torch.float32,
        device_map="auto" if cuda else None, attn_implementation="sdpa",
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    name = f"{args.model}+{args.adapter.name}" if args.adapter else args.model

    cases = read_jsonl(args.cases)[: args.limit]
    done = set()
    if args.out.exists():
        done = {(r["case_id"], r["sample"]) for r in read_jsonl(args.out)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sampling = (
        {"do_sample": True, "temperature": args.temperature, "top_p": args.top_p}
        if args.temperature > 0 else {"do_sample": False}
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with args.out.open("a", encoding="utf-8") as stream:
        for k, case in enumerate(cases):
            if all((case["case_id"], s) in done for s in range(args.samples)):
                continue
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": case["prompt"]}], add_generation_prompt=True,
                tokenize=False, enable_thinking=args.thinking,
            )
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            start = time.perf_counter()
            with torch.no_grad():
                output = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens, num_return_sequences=args.samples,
                    pad_token_id=pad_id, **sampling,
                )
            seconds = (time.perf_counter() - start) / args.samples
            prompt_tokens = inputs["input_ids"].shape[1]
            for s, sequence in enumerate(output):
                completion = sequence[prompt_tokens:]
                completion = completion[completion != pad_id]
                response = tokenizer.decode(completion, skip_special_tokens=True)
                if args.thinking:
                    # The thinking-mode generation prompt already opens the <think> block.
                    response = "<think>\n" + response
                row = {
                    "case_id": case["case_id"], "sample": s, "model": name,
                    "thinking": args.thinking, "temperature": args.temperature,
                    "prompt_tokens": prompt_tokens, "completion_tokens": len(completion),
                    "hit_token_limit": len(completion) >= args.max_new_tokens,
                    "seconds": round(seconds, 2), "response": response,
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"[{k + 1}/{len(cases)}] {case['case_id']} {seconds:.1f} s/attempt", flush=True)


if __name__ == "__main__":
    main()
