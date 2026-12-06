"""Merge a LoRA adapter from train_sft.py into a full copy of the base checkpoint, for vLLM.

train_sft.py trains the text-only Qwen3.5 model, so adapter weights are named
model.layers.N.*, while the released checkpoint (and vLLM) use model.language_model.layers.N.*.
vLLM skips LoRA weights whose names it does not recognize, so we fold each update
(B @ A * alpha / r) into the base weight instead and save a complete model folder.

    python qwen_editor/merge_adapter.py --adapter runs_mt/sft-sonnet --out runs_mt/sft-sonnet-merged
"""
import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

ADAPTER_PREFIX = "base_model.model.model.layers."
BASE_PREFIX = "model.language_model.layers."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=None, help="base model id; default: the adapter's base_model_name_or_path")
    args = parser.parse_args()

    config = json.loads((args.adapter / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    base = Path(snapshot_download(args.model or config["base_model_name_or_path"]))
    lora = safe_open(str(args.adapter / "adapter_model.safetensors"), "pt")
    pairs = {}
    for key in lora.keys():
        assert key.startswith(ADAPTER_PREFIX) and key.endswith((".lora_A.weight", ".lora_B.weight")), key
        module = key[len(ADAPTER_PREFIX):].rsplit(".lora_", 1)[0]
        pairs.setdefault(BASE_PREFIX + module + ".weight", {})[key.rsplit(".", 2)[-2]] = key

    args.out.mkdir(parents=True, exist_ok=True)
    for f in base.iterdir():
        if not f.name.endswith(".safetensors"):
            shutil.copy(f, args.out / f.name)
    merged = 0
    for shard in sorted(base.glob("*.safetensors")):
        tensors = {}
        with safe_open(str(shard), "pt") as src:
            for name in src.keys():
                t = src.get_tensor(name)
                if name in pairs:
                    a = lora.get_tensor(pairs[name]["lora_A"]).float()
                    b = lora.get_tensor(pairs[name]["lora_B"]).float()
                    t = (t.float() + scale * (b @ a)).to(t.dtype)
                    merged += 1
                tensors[name] = t.contiguous()
            meta = src.metadata()
        save_file(tensors, str(args.out / shard.name), metadata=meta)
    if merged != len(pairs):
        raise SystemExit(f"merged {merged} of {len(pairs)} LoRA modules: names did not all match")
    print(f"merged {merged} LoRA modules (scale {scale}) into {args.out}")


if __name__ == "__main__":
    main()
