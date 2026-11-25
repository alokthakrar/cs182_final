import json

import pytest

from conftest import PILOT_RUN
from core import apply_patch, model_from_weights, parse_response, score_case


def test_parse_plain_and_wrapped_json():
    answer = {"edits": [{"param": "W2", "index": [5], "value": 1.5}], "rationale": "r"}
    text = json.dumps(answer)
    assert parse_response(text) == answer
    assert parse_response("Here is my patch:\n```json\n" + text + "\n```\nDone.") == answer


def test_parse_ignores_json_drafted_while_thinking():
    draft = '{"edits":[{"param":"W2","index":[0],"value":9}]}'
    final = '{"edits":[{"param":"W2","index":[1],"value":2}],"rationale":"r"}'
    assert parse_response(f"<think>maybe {draft}</think>\n{final}")["edits"][0]["index"] == [1]
    # thinking-mode generation starts inside the block, so there is no opening tag
    assert parse_response(f"maybe {draft}</think>{final}")["edits"][0]["index"] == [1]


def test_parse_rejects_unfinished_thinking_and_missing_answer():
    with pytest.raises(ValueError, match="unfinished"):
        parse_response('<think>trying {"edits":[]}')
    with pytest.raises(ValueError, match="no JSON"):
        parse_response("<think>done</think> I cannot find the fault.")
    with pytest.raises(ValueError, match="no JSON"):
        parse_response('{"patch": []}')


def test_parse_takes_last_answer():
    first = '{"edits":[{"param":"b2","index":[],"value":0}]}'
    last = '{"edits":[]}'
    assert parse_response(first + " on second thought " + last) == {"edits": []}


def pilot_model():
    return model_from_weights(json.loads((PILOT_RUN / "altered_weights.json").read_text()))


@pytest.mark.parametrize("edits", [
    [{"param": "W2", "index": [i], "value": 0.0} for i in range(7)],
    [{"param": "W2", "index": [3], "value": 1.0}, {"param": "W2", "index": [3], "value": 2.0}],
    [{"param": "W2", "index": [96], "value": 1.0}],
    [{"param": "W2", "index": [-1], "value": 1.0}],
    [{"param": "W1", "index": [3], "value": 1.0}],
    [{"param": "W1", "index": [3, 12], "value": 1.0}],
    [{"param": "W2", "index": [True], "value": 1.0}],
    [{"param": "W2", "index": [3], "value": True}],
    [{"param": "W2", "index": [3], "value": "1.0"}],
    [{"param": "W2", "index": [3], "value": float("nan")}],
    [{"param": "W2", "index": [3], "value": float("inf")}],
    [{"param": "W2", "index": [3], "value": 1e40}],
    [{"param": "W3", "index": [3], "value": 1.0}],
    [{"param": "W2", "value": 1.0}],
    ["W2[3]=1"],
])
def test_apply_patch_rejects_invalid_edits(edits):
    with pytest.raises((ValueError, KeyError, TypeError)):
        apply_patch(pilot_model(), {"edits": edits}, max_edits=6)


def test_apply_patch_accepts_every_parameter_kind():
    model = pilot_model()
    apply_patch(model, {"edits": [
        {"param": "W1", "index": [0, 11], "value": 0.25},
        {"param": "b1", "index": [95], "value": -1},
        {"param": "W2", "index": [0], "value": 2.5},
        {"param": "b2", "index": [], "value": 0.125},
    ]}, max_edits=6)
    assert model[0].weight[0, 11].item() == 0.25
    assert model[0].bias[95].item() == -1
    assert model[-1].weight[0, 0].item() == 2.5
    assert model[-1].bias[0].item() == 0.125


def test_score_reproduces_pilot_counts(pilot_case):
    result = score_case(pilot_case, (PILOT_RUN / "agent_response.txt").read_text())
    archived = json.loads((PILOT_RUN / "results.json").read_text())["results"]["one_shot_editor"]
    assert result["status"] == "valid"
    assert (result["recovered"], result["to_recover"]) == (199, 199)
    assert (result["preserved"], result["to_preserve"]) == (825, 825)
    assert result["recovered"] == archived["recovery"]["correct"]
    assert result["preserved"] == archived["preservation"]["correct"]
    assert result["weights_changed"] == archived["changed_parameters"] == 2
    assert result["exact_repair"]


def test_invalid_patch_scores_as_no_change(pilot_case):
    result = score_case(pilot_case, "I am not sure.")
    assert result["status"].startswith("invalid")
    assert result["recovered"] == 0 and result["preserved"] == result["to_preserve"] == 825
    assert result["weights_changed"] == 0


def test_pilot_replay_reproduces_archived_counts():
    import subprocess
    import sys

    from conftest import ROOT

    result = subprocess.run([sys.executable, "-I", str(ROOT / "pilot" / "pilot.py"), "replay"],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert "Replay matches the archived counts" in result.stderr
