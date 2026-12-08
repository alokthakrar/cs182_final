"""Fast generation with vLLM: same prompts and output rows as generate.py, batched over all cases.

Prompts are rendered with the same chat template call as generate.py (thinking off) and
passed to vLLM as token ids, so both scripts see identical inputs.

    python qwen_editor/vllm_generate.py --cases runs_mt/oracle/test_inputs.jsonl --out runs/base.jsonl \
        --responses-dir runs/base-test
    python qwen_editor/vllm_generate.py --adapter runs_mt/sft-sonnet --samples 8 --temperature 0.8 ...
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import read_jsonl  # noqa: E402
from generate import as_case  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter folder from train_sft.py")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--responses-dir", type=Path, help="also write sample 0 to <dir>/<case_id>.json")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--gpu-memory", type=float, default=0.85, help="fraction of GPU memory vLLM may use")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.samples > 1 and args.temperature == 0:
        raise SystemExit("--samples above 1 needs --temperature above 0")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cases = [as_case(row) for row in read_jsonl(args.cases)][: args.limit]
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": c["prompt"]}], add_generation_prompt=True,
                                             tokenize=True, enable_thinking=False) for c in cases]
    prompts = [p["input_ids"] if isinstance(p, dict) or hasattr(p, "keys") else p for p in prompts]
    llm_kwargs = dict(model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory,
                      enable_prefix_caching=True, seed=args.seed, dtype="bfloat16",
                      limit_mm_per_prompt={"image": 0, "video": 0})
    lora = None
    if args.adapter:
        from vllm.lora.request import LoRARequest
        rank = json.loads((args.adapter / "adapter_config.json").read_text())["r"]
        llm_kwargs.update(enable_lora=True, max_lora_rank=max(rank, 8), max_loras=1)
        lora = LoRARequest(args.adapter.name, 1, str(args.adapter))
    llm = LLM(**llm_kwargs)
    params = SamplingParams(n=args.samples, temperature=args.temperature, top_p=args.top_p if args.temperature > 0 else 1.0,
                            max_tokens=args.max_new_tokens, seed=args.seed)
    start = time.perf_counter()
    outputs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params, lora_request=lora)
    seconds = time.perf_counter() - start
    name = f"{args.model}+{args.adapter.name}" if args.adapter else args.model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.responses_dir:
        args.responses_dir.mkdir(parents=True, exist_ok=True)
    per_attempt = seconds / max(1, len(cases) * args.samples)
    with args.out.open("w", encoding="utf-8") as stream:
        for case, prompt, out in zip(cases, prompts, outputs):
            for s, comp in enumerate(out.outputs):
                row = {"case_id": case["case_id"], "sample": s, "model": name, "thinking": False,
                       "temperature": args.temperature, "prompt_tokens": len(prompt),
                       "completion_tokens": len(comp.token_ids),
                       "hit_token_limit": len(comp.token_ids) >= args.max_new_tokens,
                       "seconds": round(per_attempt, 3), "response": comp.text}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                if args.responses_dir and s == 0:
                    (args.responses_dir / f"{case['case_id']}.json").write_text(comp.text, encoding="utf-8")
    print(f"{len(cases)} cases x {args.samples} samples in {seconds:.0f} s ({per_attempt:.2f} s per attempt, batched)")


if __name__ == "__main__":
    main()
