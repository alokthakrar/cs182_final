"""Distill and evaluate a Qwen2.5 checkpoint on blind weight-repair prompts."""
import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LoRAProjection(torch.nn.Module):
    """A frozen linear layer with a trainable rank-eight additive update."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        rank, alpha = 8, 16
        self.scale = alpha / rank
        self.down = torch.nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = torch.nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, x):
        update = self.up(self.down(x.float())) * self.scale
        return self.base(x) + update.to(x.dtype)

    @torch.no_grad()
    def merge(self):
        delta = (self.up.weight @ self.down.weight) * self.scale
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        return self.base


def tensor(tokens, device):
    return torch.tensor([tokens], dtype=torch.long, device=device)


def encode(tokenizer, messages, training):
    roles = [m["role"] for m in messages]
    if roles != (["user", "assistant"] if training else ["user"]):
        raise ValueError(f"Unexpected message roles: {roles}")
    weights = json.loads(messages[0]["content"])["checkpoint"]
    if not (len(weights["W1"]) == 96 and all(len(row) == 12 for row in weights["W1"])
            and len(weights["b1"]) == len(weights["W2"]) == 96
            and isinstance(weights["b2"], (float, int))):
        raise ValueError("Expected the full 1,345-parameter checkpoint")
    prompt = tokenizer.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True)
    if not training:
        return prompt, []
    complete = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if complete[:len(prompt)] != prompt:
        raise ValueError("Assistant boundary differs between chat templates")
    suffix = complete[len(prompt):]
    return prompt, suffix[:suffix.index(tokenizer.eos_token_id) + 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "infer"])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", help="Hub commit hash for pinned model and tokenizer")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=182)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    training = args.mode == "train"
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if not rows or args.epochs < 1 or args.max_new_tokens < 1:
        parser.error("Nonempty dataset and positive epochs and generation budget required")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
        dtype=torch.bfloat16 if args.device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32)
    model.to(args.device)
    samples = [encode(tok, row["messages"], training) for row in rows]
    longest = max(len(p) + (len(a) if training else args.max_new_tokens) for p,a in samples)
    if longest > model.config.max_position_embeddings:
        raise ValueError(f"{longest} tokens exceed model context. Truncation would remove weights.")
    print(f"{len(rows)} samples, longest sequence incl. answer budget {longest}, model context {model.config.max_position_embeddings}", flush=True)
    if args.out.exists():
        parser.error("Use a new output directory")
    if training:
        model.requires_grad_(False)
        mlp = model.model.layers[-1].mlp
        adapter = LoRAProjection(mlp.down_proj)
        mlp.down_proj = adapter
        optimizer = torch.optim.AdamW([adapter.down.weight, adapter.up.weight], lr=args.lr, weight_decay=0.0)
        model.train()
        for epoch in range(args.epochs):
            rng.shuffle(samples)
            for prompt, answer in samples:
                optimizer.zero_grad(set_to_none=True)
                tokens = tensor(prompt + answer[:-1], args.device)
                logits = model(tokens, use_cache=False, logits_to_keep=len(answer)).logits[0]
                loss = torch.nn.functional.cross_entropy(logits.float(), tensor(answer, args.device)[0])
                loss.backward()
                optimizer.step()
            print(f"Epoch {epoch+1} finished", flush=True)
        args.out.mkdir(parents=True)
        mlp.down_proj = adapter.merge()
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
    else:
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids) or any(not i.isalnum() for i in ids):
            raise ValueError("Invalid or duplicate case IDs")
        args.out.mkdir(parents=True)
        model.eval()
        with torch.inference_mode():
            for case, (prompt, _) in zip(ids, samples):
                encoded = tensor(prompt, args.device)
                generated = model.generate(encoded, attention_mask=torch.ones_like(encoded),
                    do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tok.eos_token_id)
                answer = tok.decode(generated[0, len(prompt):], skip_special_tokens=True)
                (args.out / f"{case}.json").write_text(answer)


if __name__ == "__main__":
    main()
