"""The part that remembers: a run split through a file equals one run, bit for bit."""

import json

import numpy as np
import pytest

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.trainer import Settings, Trainer, q_sha256


# Splits on, around and away from the 100-day episode boundary.
@pytest.mark.parametrize("first, second", [(1, 1), (99, 1), (100, 1), (100, 100),
                                           (101, 399), (250, 250), (1, 999), (999, 1)])
def test_split_run_through_file_equals_one_run(tmp_path, first, second):
    settings = Settings(fee=200, seed=11)
    whole = Trainer(settings)
    whole.train(first + second)

    part = Trainer(settings)
    part.train(first)
    checkpoint.save(part, tmp_path / "ckpt.json")
    resumed = checkpoint.load(tmp_path / "ckpt.json")
    resumed.train(second)

    assert resumed.days_trained == first + second
    assert q_sha256(resumed.q) == q_sha256(whole.q)
    assert np.array_equal(resumed.visits, whole.visits)
    assert resumed.env.get_state() == whole.env.get_state()


def test_many_sessions_equal_one_run(tmp_path):
    settings = Settings(fee=100, seed=5)
    whole = Trainer(settings)
    whole.train(1000)
    path = tmp_path / "ckpt.json"
    checkpoint.save(Trainer(settings), path)
    for days in (37, 63, 100, 200, 600):
        trainer = checkpoint.load(path)
        trainer.train(days)
        checkpoint.save(trainer, path)
    assert q_sha256(checkpoint.load(path).q) == q_sha256(whole.q)


def test_resume_does_not_replay_old_days(tmp_path, monkeypatch):
    trainer = Trainer(Settings(fee=0, seed=0))
    trainer.train(5000)
    checkpoint.save(trainer, tmp_path / "ckpt.json")
    steps = []
    original = core.InventoryEnv.step
    monkeypatch.setattr(core.InventoryEnv, "step",
                        lambda self, a: steps.append(a) or original(self, a))
    resumed = checkpoint.load(tmp_path / "ckpt.json")
    resumed.train(10)
    assert len(steps) == 10


def test_round_trip_keeps_settings_including_inf(tmp_path):
    trainer = Trainer(Settings(fee=0, seed=2, alpha=0.1, half_life=float("inf")))
    trainer.train(321)
    checkpoint.save(trainer, tmp_path / "ckpt.json")
    loaded = checkpoint.load(tmp_path / "ckpt.json")
    assert loaded.settings == trainer.settings
    assert q_sha256(loaded.q) == q_sha256(trainer.q)


@pytest.mark.parametrize("damage", ["truncate", "flip", "empty", "not_json", "other_json",
                                    "version"])
def test_bad_checkpoint_raises_checkpoint_error(tmp_path, damage):
    trainer = Trainer(Settings(fee=0, seed=0))
    trainer.train(100)
    path = tmp_path / "ckpt.json"
    checkpoint.save(trainer, path)
    text = path.read_text()
    doc = json.loads(text)
    if damage == "truncate":
        path.write_text(text[: len(text) // 2])
    elif damage == "flip":  # still valid JSON: the checksum catches it
        doc["payload"]["trainer"]["days_trained"] += 1
        path.write_text(json.dumps(doc))
    elif damage == "empty":
        path.write_text("")
    elif damage == "not_json":
        path.write_bytes(b"\x00\xff garbage")
    elif damage == "other_json":
        path.write_text('{"hello": 1}')
    else:
        doc["version"] = 99
        path.write_text(json.dumps(doc))
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.load(path)


def test_missing_checkpoint_raises_checkpoint_error(tmp_path):
    with pytest.raises(checkpoint.CheckpointError, match="not found"):
        checkpoint.load(tmp_path / "nope.json")
