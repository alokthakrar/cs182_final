#!/usr/bin/env bash
# Base vs. fine-tuned Qwen on the multi-task repair cases, on one GPU.
# Run from the repo root on the pod. Steps:
#   setup   install packages and download the model
#   base    base Qwen on the test (and val) prompts, three processes side by side
#   train   LoRA SFT on a pairs file:  train <pairs.jsonl> <run name>
#   tuned   Qwen plus an adapter:      tuned <run name>
#   score   score a responses folder:  score <name> [split]
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3.5-4B}
INPUTS=${INPUTS:-runs_mt/oracle}   # test_inputs.jsonl and val_inputs.jsonl from multitask/score.py
SHARDS=${SHARDS:-3}
SPLITS=${SPLITS:-test}
PY=${PY:-python}

gen() {  # gen <name> <split> [extra generate.py args]
  local name=$1 split=$2; shift 2
  local pids=()
  for k in $(seq 0 $((SHARDS - 1))); do
    $PY qwen_editor/generate.py --model "$MODEL" --cases "$INPUTS/${split}_inputs.jsonl" \
      --out "runs_mt/$name-$split.$k.jsonl" --responses-dir "runs_mt/$name-$split" \
      --max-new-tokens 512 --shard "$k/$SHARDS" "$@" > "runs_mt/$name-$split.$k.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
}

case ${1:-} in
  setup)
    $PY -m pip install -q transformers==5.24.1 peft==0.22.0 trl==1.18.2 datasets==5.2.0 accelerate==1.16.0 pytest
    $PY -m pip install -q flash-linear-attention
    $PY -m pip install -q causal-conv1d --no-build-isolation || echo "causal-conv1d failed; transformers uses its torch fallback"
    hf download "$MODEL" > /dev/null
    ;;
  base)
    for split in $SPLITS; do gen base "$split"; done
    ;;
  train)
    $PY qwen_editor/train_sft.py --model "$MODEL" --data "$2" --out "runs_mt/$3" "${@:4}"
    ;;
  tuned)
    for split in $SPLITS; do gen "$2" "$split" --adapter "runs_mt/$2"; done
    ;;
  score)
    split=${3:-test}
    cd weight-space-distillation
    $PY multitask/score.py --editor "$2" --split "$split" --responses "../runs_mt/$2-$split" \
      --out "../runs_mt/scored/$2-$split"
    ;;
  *)
    sed -n 2,9p "$0"; exit 1
    ;;
esac
