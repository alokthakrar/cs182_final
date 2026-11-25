"""Score editor responses on cases, compare methods, and filter verified pairs.

A responses file is JSONL with one row per attempt: {"case_id", "response"},
plus optional "model", "sample", "seconds", "prompt_tokens", "completion_tokens".
"oracle" and "none" stand for the oracle patch and an empty patch.

Compare base and fine-tuned Qwen (and Astra, given its responses) on held-out cases:

    python qwen_editor/score.py --cases cases/heldout.jsonl \
        --responses none oracle runs/base.jsonl runs/sft.jsonl runs/astra_heldout.jsonl

Keep only responses that fully repair their case, as SFT data:

    python qwen_editor/score.py --cases cases/train.jsonl --responses runs/astra_train.jsonl \
        --write-sft sft/astra_verified.jsonl
"""

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import patch_to_response, read_jsonl, score_case, write_jsonl  # noqa: E402

ORACLE_RATIONALE = "Restore the planted fault's original values."


def load_responses(spec, cases):
    if spec == "oracle":
        return "oracle", [
            {"case_id": c["case_id"], "response": patch_to_response(c["oracle_patch"], ORACLE_RATIONALE)}
            for c in cases.values()
        ]
    if spec == "none":
        return "no repair", [
            {"case_id": c["case_id"], "response": '{"edits":[],"rationale":"no change"}'}
            for c in cases.values()
        ]
    return Path(spec).stem, read_jsonl(spec)


def summarize(scored):
    n = len(scored)
    if not n:
        return {}
    rec = [s["recovered"] / s["to_recover"] for s in scored if s["to_recover"]]
    pre = [s["preserved"] / s["to_preserve"] for s in scored if s["to_preserve"]]
    out = {
        "attempts": n,
        "valid": sum(s["status"] == "valid" for s in scored) / n,
        "exact": sum(s["exact_repair"] for s in scored) / n,
        "recovery": statistics.mean(rec) if rec else float("nan"),
        "preservation": statistics.mean(pre) if pre else float("nan"),
        "test_acc": statistics.mean(s["test_correct"] / s["test_total"] for s in scored),
        "weights_changed": statistics.mean(s["weights_changed"] for s in scored),
    }
    tokens = [s["completion_tokens"] for s in scored if s.get("completion_tokens") is not None]
    if tokens:
        out["completion_tokens"] = statistics.mean(tokens)
    return out


def print_table(rows, columns):
    header = ["method"] + columns
    lines = [header] + [
        [name] + [
            ("" if summary.get(c) is None else
             f"{summary[c]:.0f}" if c in ("attempts", "completion_tokens") else
             f"{summary[c]:.2f}" if c == "weights_changed" else f"{100 * summary[c]:.1f}%")
            for c in columns
        ]
        for name, summary in rows
    ]
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    for k, line in enumerate(lines):
        print("  ".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(line, widths))))
        if k == 0:
            print("  ".join("-" * w for w in widths))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--responses", nargs="+", required=True)
    parser.add_argument("--by-fault", action="store_true", help="also break results down by fault type")
    parser.add_argument("--scored-out", type=Path, help="folder for per-attempt scores, one JSONL per method")
    parser.add_argument("--write-sft", type=Path, help="write verified prompt-response pairs here")
    parser.add_argument("--min-recovery", type=float, default=1.0)
    parser.add_argument("--min-preservation", type=float, default=1.0)
    parser.add_argument("--max-per-case", type=int, default=1, help="verified pairs kept per case")
    args = parser.parse_args()

    cases = {c["case_id"]: c for c in read_jsonl(args.cases)}
    columns = ["attempts", "valid", "exact", "recovery", "preservation", "test_acc", "weights_changed"]
    table, by_fault, verified = [], defaultdict(list), []
    for spec in args.responses:
        name, responses = load_responses(spec, cases)
        scored = []
        missing = 0
        for row in responses:
            case = cases.get(row["case_id"])
            if case is None:
                missing += 1
                continue
            result = score_case(case, row["response"])
            result.update({k: row[k] for k in ("case_id", "sample", "completion_tokens", "seconds") if k in row})
            result["fault_type"] = case["fault"]["type"]
            scored.append(result)
            if (
                result["status"] == "valid"
                and result["to_recover"]
                and result["recovered"] / result["to_recover"] >= args.min_recovery
                and result["preserved"] / max(result["to_preserve"], 1) >= args.min_preservation
            ):
                verified.append({"case_id": case["case_id"], "prompt": case["prompt"], "response": row["response"],
                                 "source": name})
        if missing:
            print(f"warning: {missing} responses in {spec} name cases not in {args.cases}", file=sys.stderr)
        unanswered = len(set(cases) - {s["case_id"] for s in scored})
        if unanswered:
            print(f"warning: {spec} has no response for {unanswered} of {len(cases)} cases", file=sys.stderr)
        summary = summarize(scored)
        if "completion_tokens" in summary and "completion_tokens" not in columns:
            columns.append("completion_tokens")
        table.append((name, summary))
        for fault in sorted({s["fault_type"] for s in scored}):
            by_fault[fault].append((name, summarize([s for s in scored if s["fault_type"] == fault])))
        if args.scored_out:
            args.scored_out.mkdir(parents=True, exist_ok=True)
            write_jsonl(args.scored_out / f"{name}.jsonl", scored)

    print(f"{len(cases)} cases in {args.cases}\n")
    print_table(table, columns)
    if args.by_fault:
        for fault, rows in by_fault.items():
            print(f"\n{fault}")
            print_table(rows, columns)

    if args.write_sft:
        per_case = defaultdict(int)
        kept = []
        for pair in verified:
            if per_case[pair["case_id"]] < args.max_per_case:
                per_case[pair["case_id"]] += 1
                kept.append(pair)
        args.write_sft.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.write_sft, kept)
        print(f"\nwrote {len(kept)} verified pairs from {len(per_case)} cases to {args.write_sft}")


if __name__ == "__main__":
    main()
