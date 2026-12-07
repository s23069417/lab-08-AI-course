"""The Lab 07 functions still pass the supplied checks."""

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_supplied_check():
    core.check_bellman_backup(bellman_backup)


def test_q_learning_functions_pass_supplied_check():
    core.check_q_learning(epsilon_greedy, q_update)


def test_value_iteration_with_our_backup_converges():
    result = core.run_value_iteration(core.ShopParams(), 0.95, bellman_backup)
    assert result.score > 0
