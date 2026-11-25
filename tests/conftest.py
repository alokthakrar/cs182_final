import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EDITOR = ROOT / "qwen_editor"
PILOT_RUN = ROOT / "pilot" / "run"
TINY_MODEL = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink"
sys.path.insert(0, str(EDITOR))


def run_script(name, *args, timeout=1800):
    result = subprocess.run(
        [sys.executable, "-I", str(EDITOR / name), *map(str, args)],
        capture_output=True, text=True, timeout=timeout, cwd=ROOT,
    )
    if result.returncode != 0:
        raise AssertionError(f"{name} failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


@pytest.fixture(scope="session")
def small_cases(tmp_path_factory):
    """Cases from 4 training and 2 held-out networks, shift_b1 held out."""
    out = tmp_path_factory.mktemp("cases")
    run_script("make_cases.py", "--out", out, "--train-nets", 4, "--heldout-nets", 2,
               "--heldout-fault", "shift_b1", "--first-seed", 1000)
    return out


@pytest.fixture(scope="session")
def short_cases(tmp_path_factory):
    """Cases on 24-unit networks, so prompts are short enough for model tests on a CPU."""
    out = tmp_path_factory.mktemp("short_cases")
    run_script("make_cases.py", "--out", out, "--train-nets", 3, "--heldout-nets", 1,
               "--hidden", 24, "--faults-per-type", 1, "--first-seed", 2000)
    return out


@pytest.fixture(scope="session")
def pilot_case():
    from make_cases import dataset

    x, y, splits = dataset()
    test = splits["test"]
    return {
        "case_id": "pilot",
        "altered_weights": json.loads((PILOT_RUN / "altered_weights.json").read_text()),
        "max_edits": 6,
        "fault": {"type": "swap_w2"},
        "eval": {"x": x[test].int().tolist(), "y": y[test].tolist()},
    }
