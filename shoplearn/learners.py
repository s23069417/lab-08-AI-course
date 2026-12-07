"""The three learning functions of Lab 07, with the signatures lab08_core expects."""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """One-step lookahead q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2].

    Returns q of shape (states, actions), -inf on orders that do not fit.
    """
    expected_next = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon a random legal order, otherwise the greedy one.

    Ties among greedy orders go to the smaller order (np.argmax takes the first).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(legal[rng.integers(len(legal))])
    row = np.where(mask[state], q[state], -np.inf)
    return int(np.argmax(row))


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Move q[state, action] a step alpha towards reward + gamma * max_a' q[next_state, a']."""
    best_next = np.max(q[next_state][mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
