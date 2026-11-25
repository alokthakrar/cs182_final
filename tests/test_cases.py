import hashlib
import json
import random

import pytest
import torch

from conftest import PILOT_RUN, read_jsonl, run_script
from core import apply_patch, model_from_weights, predict, score_case
from make_cases import FAULT_TYPES, apply_changes, dataset, fault_candidates, make_prompt, train_clean


@pytest.fixture(scope="module")
def data():
    return dataset()


def test_dataset_matches_pilot_splits(data):
    x, y, splits = data
    rows = (PILOT_RUN / "dataset.csv").read_text().splitlines()[1:]
    assert len(rows) == 4096
    for row in rows:
        fields = row.split(",")
        i = int(fields[0])
        assert [int(v) for v in fields[2:14]] == x[i].int().tolist()
        assert int(fields[14]) == int(y[i])
    pilot_splits = {name: sorted(int(r.split(",")[0]) for r in rows if r.split(",")[1] == name) for name in splits}
    for name, ids in splits.items():
        assert sorted(ids.tolist()) == pilot_splits[name]


def test_rebuilds_pilot_fault_and_prompt(data):
    x, y, splits = data
    clean = json.loads((PILOT_RUN / "clean_weights.json").read_text())
    setup = json.loads((PILOT_RUN / "setup.json").read_text())
    damage, changes = min(
        fault_candidates(clean, "swap_w2", x[splits["calibration"]], y[splits["calibration"]]),
        key=lambda c: abs(c[0] - 0.20),
    )
    assert sorted(c[1][0] for c in changes) == setup["fault"]["indices"] == [5, 59]
    assert round(damage * 512) == setup["fault"]["new_calibration_errors"] == 97
    altered = apply_changes(clean, changes)
    assert altered == json.loads((PILOT_RUN / "altered_weights.json").read_text())
    prompt = make_prompt(altered, x, y, setup["support_ids_in_prompt_order"], 6)
    assert prompt == (PILOT_RUN / "editor_prompt.txt").read_text()
    assert hashlib.sha256(prompt.encode()).hexdigest() == json.loads(
        (PILOT_RUN / "editor_run.json").read_text())["prompt_sha256"]


@pytest.mark.parametrize("kind", FAULT_TYPES)
def test_fast_damage_matches_forward_pass(data, kind):
    x, y, splits = data
    cal = splits["calibration"]
    clean = train_clean(1000, 96, x[splits["train"]], y[splits["train"]])
    right = predict(model_from_weights(clean), x[cal]) == y[cal]
    candidates = fault_candidates(clean, kind, x[cal], y[cal])
    sample = sorted(candidates, key=lambda c: -c[0])[:10] + random.Random(0).sample(candidates, 20)
    for damage, changes in sample:
        broken = (predict(model_from_weights(apply_changes(clean, changes)), x[cal]) != y[cal]) & right
        assert abs(broken.sum().item() / right.sum().item() - damage) < 1e-9, changes


def test_case_invariants(small_cases, data):
    x, y, splits = data
    train, heldout = read_jsonl(small_cases / "train.jsonl"), read_jsonl(small_cases / "heldout.jsonl")
    assert len(train) >= 10 and len(heldout) >= 5
    assert {c["network_seed"] for c in train}.isdisjoint({c["network_seed"] for c in heldout})
    assert "shift_b1" not in {c["fault"]["type"] for c in train}
    assert "shift_b1" in {c["fault"]["type"] for c in heldout}
    ids = [c["case_id"] for c in train + heldout]
    assert len(ids) == len(set(ids))
    pool, test = set(splits["repair_pool"].tolist()), splits["test"].tolist()
    for case in train + heldout:
        clean, altered = case["clean_weights"], case["altered_weights"]
        assert altered != clean
        assert len(case["oracle_patch"]["edits"]) <= case["max_edits"]
        assert 0.03 <= case["fault"]["calibration_damage"] <= 0.30
        # the prompt shows the altered checkpoint, not the clean one or the fault
        payload = json.loads(case["prompt"].rsplit("\n\n", 1)[1])
        assert payload["checkpoint"] == altered
        assert case["fault"]["type"] not in case["prompt"]
        assert set(case["support_ids"]) <= pool and len(case["support_ids"]) == 5
        assert [e["x"] for e in payload["labeled_examples"]] == [x[i].int().tolist() for i in case["support_ids"]]
        assert [e["y"] for e in payload["labeled_examples"]] == [int(y[i]) for i in case["support_ids"]]
        assert case["eval"]["ids"] == test
        # at least one example shows the damage
        altered_model = model_from_weights(altered)
        support = torch.tensor(case["support_ids"])
        assert (predict(altered_model, x[support]) != y[support]).any()
        # the oracle patch restores the clean checkpoint exactly
        fixed = model_from_weights(altered)
        apply_patch(fixed, case["oracle_patch"], case["max_edits"])
        for a, b in zip(fixed.parameters(), model_from_weights(clean).parameters()):
            assert torch.equal(a, b)
        oracle = score_case(case, json.dumps(case["oracle_patch"]))
        assert oracle["exact_repair"] and oracle["to_recover"] > 0


def test_generator_is_deterministic(tmp_path):
    for name in ("a", "b"):
        run_script("make_cases.py", "--out", tmp_path / name, "--train-nets", 1, "--heldout-nets", 1)
    for split in ("train", "heldout"):
        assert (tmp_path / "a" / f"{split}.jsonl").read_bytes() == (tmp_path / "b" / f"{split}.jsonl").read_bytes()
