"""Command line: python -m shoplearn train | evaluate | compare.

Every expected failure (bad argument, unreadable checkpoint, settings that do not match) ends
with exit code 2 and one line on standard error, never a traceback, and never writes --out.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, Settings, Trainer, q_sha256

DEFAULT_ALPHA, DEFAULT_HALF_LIFE, DEFAULT_EPSILON = 0.5, 50.0, 0.2


class UsageError(Exception):
    """An error caused by what the user asked for."""


# --- argument types: each rejects values outside the allowed range -------------------------

def _int_at_least(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    return parse


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (inf allowed), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


class _Parser(argparse.ArgumentParser):
    """argparse, but errors exit with code 2 and a one-line message (no usage dump)."""

    def error(self, message):
        self.exit(2, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="shoplearn", description="A Q-learning shop manager that remembers.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    t = sub.add_parser("train", help="train (or continue training) and write a checkpoint")
    t.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, >= 0")
    t.add_argument("--days", type=_int_at_least(1), required=True, help="days in this run")
    t.add_argument("--seed", type=_int_at_least(0), required=True, help="seed of the run")
    t.add_argument("--out", required=True, help="checkpoint file to write")
    t.add_argument("--resume", help="checkpoint to continue from")
    t.add_argument("--alpha", type=_alpha, help="first step size (default 0.5)")
    t.add_argument("--half-life", type=_half_life, help="step-size half-life (default 50)")
    t.add_argument("--epsilon", type=_epsilon, help="exploration probability (default 0.2)")

    e = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    e.add_argument("file", help="checkpoint file")

    c = sub.add_parser("compare", help="compare the three routes of Lab 07")
    c.add_argument("--fee", type=_int_at_least(0), required=True)
    c.add_argument("--days", type=_int_at_least(1), required=True, help="Q-learning days")
    c.add_argument("--n-seeds", type=_int_at_least(2), required=True, help="seeds 0..K-1")
    return parser


# --- commands --------------------------------------------------------------------------------

def cmd_train(args) -> dict:
    """Train fresh or from --resume; write --out only if everything succeeded."""
    out_dir = Path(args.out).resolve().parent
    if not out_dir.is_dir():
        raise UsageError(f"cannot write --out {args.out}: folder {out_dir} does not exist")
    if args.resume is None:
        settings = Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
        trainer = Trainer(settings)
    else:
        trainer = checkpoint.load(args.resume)
        saved = trainer.settings
        given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
                 "half_life": args.half_life, "epsilon": args.epsilon}
        for name, value in given.items():
            if value is not None and value != getattr(saved, name):
                raise UsageError(f"--{name.replace('_', '-')} {value} does not match the "
                                 f"checkpoint, which was trained with {getattr(saved, name)}")
    trainer.train(args.days)
    checkpoint.save(trainer, args.out)
    return {"days_trained": trainer.days_trained, "out": args.out}


def evaluate(trainer: Trainer) -> dict:
    """The report of evaluate for a trainer."""
    params, mask = trainer.params, trainer.mask
    policy = core.greedy_policy(trainer.q, mask)
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    s = trainer.settings
    return {
        "days_trained": trainer.days_trained,
        "fee": s.fee, "seed": s.seed,
        "alpha": s.alpha, "half_life": s.half_life if math.isfinite(s.half_life) else "inf",
        "epsilon": s.epsilon,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "policy_description": core.describe_policy(policy),
        "q_sha256": q_sha256(trainer.q),
    }


def cmd_evaluate(args) -> dict:
    return evaluate(checkpoint.load(args.file))


def cmd_compare(args) -> dict:
    """The three routes on one shop, seeds 0..K-1."""
    params = core.ShopParams(order_fixed_cost=args.fee)
    cmp = core.compare_strategies(params, GAMMA, backup=bellman_backup,
                                  choose_action=epsilon_greedy, update=q_update,
                                  q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes = [{"route": r["route"], "runs": r["runs"], "regret_mean": r["regret_mean"],
               "score_mean": r["score_mean"], "score_sd": r["score_sd"]} for r in cmp.rows()]
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": cmp.optimum, "routes": routes}


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv=None) -> int:
    """Entry point. Returns the exit code."""
    args = build_parser().parse_args(argv)
    try:
        result = COMMANDS[args.command](args)
    except (UsageError, checkpoint.CheckpointError) as exc:
        print(f"shoplearn {args.command}: error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"shoplearn {args.command}: error: {exc}", file=sys.stderr)
        return 2
    if args.command == "train":
        print(f"trained {result['days_trained']} days in total; wrote {result['out']}",
              file=sys.stderr)
    else:
        print(json.dumps(result))
    return 0
