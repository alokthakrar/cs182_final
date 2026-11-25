import json

from conftest import read_jsonl, run_script


def test_compare_table_and_breakdown(small_cases):
    out = run_script("score.py", "--cases", small_cases / "heldout.jsonl", "--responses", "none", "oracle", "--by-fault")
    lines = out.splitlines()
    oracle = next(line for line in lines if line.startswith("oracle"))
    assert "100.0%" in oracle
    no_repair = next(line for line in lines if line.startswith("no repair"))
    assert " 0.0% " in no_repair
    for fault in {c["fault"]["type"] for c in read_jsonl(small_cases / "heldout.jsonl")}:
        assert fault in lines


def test_write_sft_keeps_only_full_repairs(small_cases, tmp_path):
    cases = read_jsonl(small_cases / "train.jsonl")[:4]
    oracle = json.dumps({**cases[0]["oracle_patch"], "rationale": "undo"})
    partial = json.dumps({"edits": cases[1]["oracle_patch"]["edits"][:1]})
    responses = [
        {"case_id": cases[0]["case_id"], "response": oracle, "sample": 0},
        {"case_id": cases[0]["case_id"], "response": oracle, "sample": 1},
        {"case_id": cases[1]["case_id"], "response": partial, "sample": 0},
        {"case_id": cases[2]["case_id"], "response": '{"edits":[]}', "sample": 0},
        {"case_id": cases[3]["case_id"], "response": "no idea", "sample": 0},
        {"case_id": "not-a-case", "response": oracle, "sample": 0},
    ]
    path = tmp_path / "astra.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in responses))
    run_script("score.py", "--cases", small_cases / "train.jsonl", "--responses", path,
               "--write-sft", tmp_path / "sft.jsonl", "--scored-out", tmp_path / "scored")
    pairs = read_jsonl(tmp_path / "sft.jsonl")
    kept = {p["case_id"] for p in pairs}
    assert cases[0]["case_id"] in kept and cases[2]["case_id"] not in kept and cases[3]["case_id"] not in kept
    assert sum(p["case_id"] == cases[0]["case_id"] for p in pairs) == 1
    assert all(p["prompt"] == next(c["prompt"] for c in cases if c["case_id"] == p["case_id"]) for p in pairs)
    # the partial patch is kept only if it happens to repair everything
    partial_score = next(s for s in read_jsonl(tmp_path / "scored" / "astra.jsonl") if s["case_id"] == cases[1]["case_id"])
    assert (cases[1]["case_id"] in kept) == partial_score["exact_repair"]
    assert len(read_jsonl(tmp_path / "scored" / "astra.jsonl")) == 5
