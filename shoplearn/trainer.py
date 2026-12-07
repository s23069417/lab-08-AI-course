"""Q-learning that can stop and continue: the loop of run_q_learning, split into sessions.

Trainer holds everything the next day of training depends on: the table q, the visit counts
that set the step size, the shop (stock, day of the episode, demand generator) and the
agent's exploration generator. train(n) runs n more days of exactly the loop in
lab08_core.run_q_learning, so splitting the days into sessions changes nothing.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    """What defines one training run. Fixed for the life of a checkpoint."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    @property
    def params(self) -> core.ShopParams:
        """The shop with this delivery fee."""
        return core.ShopParams(order_fixed_cost=self.fee)


class Trainer:
    """A Q-learning agent living in the shop, resumable at any day."""

    def __init__(self, settings: Settings) -> None:
        """Start a fresh run with the same seeds and initial table as run_q_learning."""
        self.settings = settings
        self.params = settings.params
        self.mask = core.legal_mask(self.params)
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        self.agent_rng = np.random.default_rng(agent_seed)
        self.env = core.InventoryEnv(self.params)
        self.q = np.zeros(self.mask.shape)
        self.q[~self.mask] = -np.inf
        self.visits = np.zeros(self.mask.shape)
        self.state, _ = self.env.reset(seed=env_seed)
        self.days_trained = 0

    def train(self, n_days: int) -> None:
        """Live n_days more days in the shop (the body of run_q_learning's loop)."""
        s = self.settings
        for _ in range(n_days):
            action = int(epsilon_greedy(self.q, self.state, s.epsilon, self.mask,
                                        self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = s.alpha / (1.0 + self.visits[self.state, action] / s.half_life)
            self.visits[self.state, action] += 1
            q_update(self.q, self.state, action, reward, next_state, step, GAMMA, self.mask)
            self.state = next_state
            if terminated or truncated:
                self.state, _ = self.env.reset()  # seed=None keeps the demand stream going
        self.days_trained += n_days


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table that evaluate prints."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
