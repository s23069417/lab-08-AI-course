"""The trainer reproduces run_q_learning, and splitting a run in memory changes nothing."""

import pytest

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, Settings, Trainer, q_sha256


def reference_q(settings, days):
    """The table lab08_core.run_q_learning ends with (captured through the update callback)."""
    box = {}

    def update(q, *args):
        box["q"] = q
        q_update(q, *args)

    core.run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, update,
                        settings.alpha, settings.half_life, settings.epsilon)
    return box["q"]


@pytest.mark.parametrize("settings, days", [
    (Settings(fee=0, seed=0), 500),
    (Settings(fee=200, seed=3), 1000),
    (Settings(fee=50, seed=7, alpha=0.3, half_life=float("inf"), epsilon=0.05), 750),
])
def test_fresh_training_matches_run_q_learning(settings, days):
    trainer = Trainer(settings)
    trainer.train(days)
    assert q_sha256(trainer.q) == q_sha256(reference_q(settings, days))


@pytest.mark.parametrize("first, second", [(1, 1), (99, 1), (100, 1), (250, 250)])
def test_two_train_calls_equal_one(first, second):
    whole = Trainer(Settings(fee=200, seed=11))
    whole.train(first + second)
    split = Trainer(Settings(fee=200, seed=11))
    split.train(first)
    split.train(second)
    assert q_sha256(split.q) == q_sha256(whole.q)
    assert split.days_trained == first + second
