"""The program as a stranger runs it: python -m shoplearn ... in a subprocess."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          cwd=ROOT if cwd is None else cwd, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})


def evaluate(path):
    result = run("evaluate", path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def train(path, days, *extra, fee=200, seed=1):
    result = run("train", "--fee", fee, "--days", days, "--seed", seed, "--out", path, *extra)
    assert result.returncode == 0, result.stderr
    return result


def assert_clean_error(result, *words):
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert result.stdout == ""
    for word in words:
        assert word in result.stderr


def test_evaluate_report(tmp_path):
    train(tmp_path / "a.json", 400)
    report = evaluate(tmp_path / "a.json")
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                "q_sha256"):
        assert key in report
    assert report["days_trained"] == 400 and report["fee"] == 200 and report["seed"] == 1
    assert len(report["policy"]) == 11
    assert all(0 <= a <= 10 - s for s, a in enumerate(report["policy"]))
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert report["regret"] >= -1e-6


def test_resume_cli_equals_one_run_and_out_may_equal_resume(tmp_path):
    train(tmp_path / "whole.json", 700)
    train(tmp_path / "part.json", 300)
    train(tmp_path / "part.json", 400, "--resume", tmp_path / "part.json")
    whole, part = evaluate(tmp_path / "whole.json"), evaluate(tmp_path / "part.json")
    assert part["days_trained"] == 700
    assert part["q_sha256"] == whole["q_sha256"]


def test_resume_takes_saved_settings(tmp_path):
    train(tmp_path / "a.json", 200, "--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.1")
    train(tmp_path / "b.json", 100, "--resume", tmp_path / "a.json")
    train(tmp_path / "c.json", 100, "--resume", tmp_path / "a.json", "--alpha", "0.3")
    train(tmp_path / "w.json", 300, "--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.1")
    hashes = {evaluate(tmp_path / n)["q_sha256"] for n in ("b.json", "c.json", "w.json")}
    assert len(hashes) == 1


def test_same_command_same_table(tmp_path):
    train(tmp_path / "1.json", 500)
    train(tmp_path / "2.json", 500)
    assert evaluate(tmp_path / "1.json") == evaluate(tmp_path / "2.json")


@pytest.mark.parametrize("flag, value, word", [
    ("--fee", "100", "--fee"), ("--seed", "2", "--seed"), ("--alpha", "0.4", "--alpha"),
    ("--half-life", "10", "--half-life"), ("--epsilon", "0.3", "--epsilon")])
def test_resume_mismatch_is_an_error_and_writes_nothing(tmp_path, flag, value, word):
    train(tmp_path / "a.json", 100)
    args = {"--fee": "200", "--seed": "1"}
    args[flag] = value
    result = run("train", "--days", 10, "--out", tmp_path / "b.json",
                 "--resume", tmp_path / "a.json", *[x for kv in args.items() for x in kv])
    assert_clean_error(result, word, "match")
    assert not (tmp_path / "b.json").exists()


def test_failed_resume_leaves_out_untouched(tmp_path):
    train(tmp_path / "a.json", 100)
    before = (tmp_path / "a.json").read_bytes()
    result = run("train", "--fee", 999, "--days", 10, "--seed", 1, "--out", tmp_path / "a.json",
                 "--resume", tmp_path / "a.json")
    assert_clean_error(result, "match")
    assert (tmp_path / "a.json").read_bytes() == before


@pytest.mark.parametrize("damage", ["truncate", "flip", "empty", "not_json", "other_json"])
def test_damaged_checkpoint_is_an_error(tmp_path, damage):
    train(tmp_path / "a.json", 100)
    path = tmp_path / "a.json"
    text = path.read_text()
    if damage == "truncate":
        path.write_text(text[: len(text) // 2])
    elif damage == "flip":  # valid JSON, one number changed: the checksum catches it
        doc = json.loads(text)
        doc["payload"]["trainer"]["days_trained"] += 1
        path.write_text(json.dumps(doc))
    elif damage == "empty":
        path.write_text("")
    elif damage == "not_json":
        path.write_bytes(b"\x00\xff garbage")
    else:
        path.write_text('{"hello": 1}')
    assert_clean_error(run("evaluate", path), "checkpoint")
    result = run("train", "--fee", 200, "--days", 5, "--seed", 1, "--out", tmp_path / "b.json",
                 "--resume", path)
    assert_clean_error(result, "checkpoint")
    assert not (tmp_path / "b.json").exists()


def test_unknown_version_is_an_error(tmp_path):
    train(tmp_path / "a.json", 50)
    doc = json.loads((tmp_path / "a.json").read_text())
    doc["version"] = 99
    (tmp_path / "a.json").write_text(json.dumps(doc))
    assert_clean_error(run("evaluate", tmp_path / "a.json"), "version")


def test_missing_checkpoint_is_an_error(tmp_path):
    assert_clean_error(run("evaluate", tmp_path / "nope.json"), "not found")
    result = run("train", "--fee", 0, "--days", 5, "--seed", 0, "--out", tmp_path / "b.json",
                 "--resume", tmp_path / "nope.json")
    assert_clean_error(result, "not found")
    assert not (tmp_path / "b.json").exists()


@pytest.mark.parametrize("args", [
    ["--days", "5", "--seed", "0"],                                  # --fee missing
    ["--fee", "0", "--seed", "0"],                                   # --days missing
    ["--fee", "0", "--days", "5"],                                   # --seed missing
    ["--fee", "-1", "--days", "5", "--seed", "0"],
    ["--fee", "1.5", "--days", "5", "--seed", "0"],
    ["--fee", "0", "--days", "0", "--seed", "0"],
    ["--fee", "0", "--days", "5", "--seed", "-3"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--alpha", "0"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--alpha", "1.01"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--alpha", "nan"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--half-life", "0"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--half-life", "-inf"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "-0.1"],
    ["--fee", "0", "--days", "5", "--seed", "0", "--epsilon", "2"],
])
def test_bad_train_arguments(tmp_path, args):
    out = tmp_path / "x.json"
    assert_clean_error(run("train", *args, "--out", out))
    assert not out.exists()


def test_out_in_missing_folder_is_an_error(tmp_path):
    result = run("train", "--fee", 0, "--days", 5, "--seed", 0,
                 "--out", tmp_path / "no" / "x.json")
    assert_clean_error(result, "does not exist")


def test_half_life_inf_is_allowed(tmp_path):
    train(tmp_path / "a.json", 50, "--half-life", "inf")


def test_compare():
    result = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    names = [r["route"] for r in report["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()


@pytest.mark.parametrize("args", [["--fee", "0", "--days", "10", "--n-seeds", "1"],
                                  ["--fee", "0", "--days", "0", "--n-seeds", "2"],
                                  ["--days", "10", "--n-seeds", "2"]])
def test_bad_compare_arguments(args):
    assert_clean_error(run("compare", *args))
