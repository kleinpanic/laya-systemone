"""The gate must refuse each way in which r16 went wrong."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import gate

CHECKER = """import json, sys
states = lambda f: {json.loads(line)["state"] for line in open(f)}
at = sys.argv.index("--final")
sys.exit(any(states(sys.argv[at + 1]) & states(f) for f in sys.argv[1:at]))
"""
SCORER = """import hashlib, json, sys
marks = json.load(open(sys.argv[sys.argv.index("--candidate") + 1]))
digest = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
json.dump({"sha256": digest, "marks": marks, "compare": {}}, open(sys.argv[sys.argv.index("--json") + 1], "w"))
"""


def entry(share, score, loss=0.5):
    return {"done": 1.0, "share": share, "score": score, "log_loss": loss}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "LEDGER", tmp_path / "ledger")
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false")):
        subprocess.run(["git", "-C", tmp_path, "config", key, value], check=True)
    row = lambda i, f: json.dumps({"id": i, "family": f, "state": i, "questions": {}, "gold": {"a": 1}}) + "\n"
    for name, text in {
        "final.jsonl": row("x", "g"),
        "train.jsonl": row("a", "one"),
        "dev.jsonl": row("b", "two"),
        "old.jsonl": row("c", "three"),
        "check.py": CHECKER,
        "score.py": SCORER,
        "good.json": json.dumps(dict.fromkeys(gate.MARKS, True)),
        "bad.json": json.dumps(dict.fromkeys(gate.MARKS, True) | {"F3": False}),
    }.items():
        (tmp_path / name).write_text(text)
    table = [entry(0, 0.5), entry(0.4, 0.6), entry(1.0, 0.9, loss=0.9)]
    for name, kept in (("model", table[1]), ("greedy", table[2]), ("base", table[0]), ("other", table[1])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_text(name)
        (tmp_path / name / "decision.json").write_text(json.dumps({"dev": table, "kept": kept}))
    return tmp_path


def run(lab, command, name="r1", **paths):
    extra = [x for k, v in paths.items() for x in (f"--{k}", str(lab / v))]
    gate.main([command, *([] if command == "release" else [name]), *extra])


def through(lab, last, **changed):
    calls = {
        "seal": {"final": "final.jsonl"},
        "train": {"train": "train.jsonl", "dev": "dev.jsonl", "checker": "check.py", "tests": "old.jsonl"},
        "choose": {"model": "model"},
        "open": {"model": "model", "base": "base", "previous": "other", "cases": "cases.jsonl"},
        "verdict": {
            "scorer": "score.py",
            "candidate": "good.json",
            "base": "good.json",
            "previous": "good.json",
            "report": "r.json",
        },
    }
    for step in gate.STEPS[: gate.STEPS.index(last) + 1]:
        run(lab, step, **(calls[step] | (changed if step == last else {})))


def test_a_passing_model_gets_a_receipt(lab, capsys):
    through(lab, "verdict")
    run(lab, "release", model="model")
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["round"] == "r1"
    assert "gold" not in (lab / "cases.jsonl").read_text()


@pytest.mark.parametrize("model", ["other", "base", "greedy"])
def test_no_release_of_a_model_that_was_not_tested(lab, model):
    through(lab, "verdict")
    with pytest.raises(gate.Refused, match="no round"):
        run(lab, "release", model=model)


def test_no_release_after_a_missed_mark(lab):
    through(lab, "verdict", candidate="bad.json")
    with pytest.raises(gate.Refused, match="failed its final test"):
        run(lab, "release", model="model")


def test_no_second_try_on_the_same_final_test(lab):
    through(lab, "verdict", candidate="bad.json")
    for step, paths in {
        "verdict": {
            "scorer": "score.py",
            "candidate": "good.json",
            "base": "good.json",
            "previous": "good.json",
            "report": "r.json",
        },
        "choose": {"model": "other"},
        "open": {"model": "other", "base": "base", "previous": "other", "cases": "cases.jsonl"},
    }.items():
        with pytest.raises(gate.Refused, match="already recorded"):
            run(lab, step, **paths)
    with pytest.raises(gate.Refused, match="already belongs"):
        run(lab, "seal", "r2", final="final.jsonl")


def test_the_final_test_opens_for_the_chosen_model_only(lab):
    through(lab, "choose")
    with pytest.raises(gate.Refused, match="not the chosen"):
        run(lab, "open", model="other", base="base", previous="other", cases="cases.jsonl")
    assert not (lab / "cases.jsonl").exists()


def test_a_crashed_scoring_run_repeats_with_the_same_models_only(lab):
    through(lab, "open")
    run(lab, "open", model="model", base="base", previous="other", cases="cases.jsonl")
    with pytest.raises(gate.Refused, match="other models"):
        run(lab, "open", model="other", base="base", previous="other", cases="cases.jsonl")


@pytest.mark.parametrize("changed", [{"train": "final.jsonl"}, {"dev": "final.jsonl"}, {"train": "old.jsonl"}])
def test_no_training_on_a_test(lab, changed):
    with pytest.raises(gate.Refused, match="overlap"):
        through(lab, "train", **changed)


def test_no_training_on_development_families(lab):
    with pytest.raises(gate.Refused, match="both training and development"):
        through(lab, "train", dev="train.jsonl")


def test_no_rental_for_rows_that_were_not_checked(lab):
    with pytest.raises(gate.Refused):
        run(lab, "permit", train="train.jsonl", dev="dev.jsonl")
    through(lab, "train")
    run(lab, "permit", train="train.jsonl", dev="dev.jsonl")
    (lab / "train.jsonl").write_text("{}")
    with pytest.raises(gate.Refused, match="not the ones"):
        run(lab, "permit", train="train.jsonl", dev="dev.jsonl")


@pytest.mark.parametrize("model, why", [("greedy", "not the model"), ("base", "not the model")])
def test_only_the_development_rule_chooses(lab, model, why):
    with pytest.raises(gate.Refused, match=why):
        through(lab, "choose", model=model)


def test_a_changed_final_test_is_refused(lab):
    through(lab, "seal")
    (lab / "final.jsonl").write_text("{}")
    with pytest.raises(gate.Refused, match="not the one that was sealed"):
        run(lab, "train", train="train.jsonl", dev="dev.jsonl", checker="check.py", tests="old.jsonl")


def test_an_edited_ledger_is_refused(lab):
    through(lab, "verdict", candidate="bad.json")
    path = lab / "ledger/r1.json"
    path.write_text(path.read_text().replace('"pass": false', '"pass": true').replace('"F3": false', '"F3": true'))
    with pytest.raises(gate.Refused, match="was edited"):
        run(lab, "release", model="model")


def test_a_check_that_cannot_run_is_a_refusal(lab):
    with pytest.raises(gate.Refused, match="could not run"):
        through(lab, "train", checker="missing.py")


def test_no_training_on_an_old_test(lab):
    old = json.loads((lab / "train.jsonl").read_text())
    (lab / "old.jsonl").write_text(json.dumps(old) + "\n")
    with pytest.raises(gate.Refused, match=r"overlap old\.jsonl"):
        through(lab, "train")
