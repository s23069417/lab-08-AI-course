# shoplearn: a Q-learning shop manager that remembers

`shoplearn` trains a tabular Q-learning agent to run the one-product shop of Lab 07
(Reinforcement Learning, Narxoz University). It can stop at any day, save everything it has
learned to a checkpoint file, and continue in a new session exactly where it stopped:
training A days and then resuming for B more gives the same Q-table, bit for bit, as
training A + B days in one go.

The shop and the Lab 07 harness are in `lab08_core.py` (supplied, unchanged). The learner
functions are in `shoplearn/learners.py`.

## Requirements

Python 3.12 and git.

## Install (from a fresh clone)

    git clone https://github.com/s23069417/lab-08-AI-course.git
    cd lab-08-AI-course
    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

On Windows activate with `.venv\Scripts\activate`. With Anaconda instead:
`conda create -n lab08 python=3.12 -y`, `conda activate lab08`, then
`pip install -r requirements.txt`.

Run every command below from the repository root.

## Run the tests

    python -m pytest

The same tests run on GitHub Actions on every push (Ubuntu and macOS, Python 3.12).

## Train, stop, continue, evaluate

Session 1: 1234 days, delivery fee 200, seed 1.

    python -m shoplearn train --fee 200 --days 1234 --seed 1 --out ckpt.json

Session 2: 1766 more days from the file (fee and seed must be repeated and match).

    python -m shoplearn train --fee 200 --days 1766 --seed 1 --resume ckpt.json --out ckpt.json

Score the greedy policy of the table:

    python -m shoplearn evaluate ckpt.json

`evaluate` prints one JSON object with `days_trained`, `fee`, `seed`, `score`, `optimum`,
`regret`, `policy` (the order for stock 0..10) and `q_sha256`. To see that resuming is exact,
train the same 3000 days in one go and compare the `q_sha256` values:

    python -m shoplearn train --fee 200 --days 3000 --seed 1 --out ckpt-whole.json
    python -m shoplearn evaluate ckpt-whole.json

Optional settings for a new run: `--alpha` (first step size, default 0.5, in (0, 1]),
`--half-life` (step-size half-life in visits, default 50, `inf` for a constant step) and
`--epsilon` (exploration, default 0.2, in [0, 1]). They are saved in the checkpoint, so you
need not repeat them when resuming; if you do, they must match.

## Compare the three routes of Lab 07

    python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3

## When something is wrong

A missing, truncated or damaged checkpoint, an unknown format version, an argument outside
its range, or a resume whose settings do not match the file: the program exits with code 2,
prints one line on standard error, and does not write `--out`.

## Layout

    lab08_core.py        the shop and the Lab 07 harness (supplied, unchanged)
    shoplearn/
      learners.py        bellman_backup, epsilon_greedy, q_update (Lab 07)
      trainer.py         the resumable Q-learning loop (Trainer)
      checkpoint.py      the versioned, checksummed JSON checkpoint
      cli.py             the command line (train / evaluate / compare)
      __main__.py        python -m shoplearn
    tests/               pytest suite
    .github/workflows/   CI
    DESIGN.md            design notes

## Options of `train`

| option | meaning | allowed values | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer >= 0 | required |
| `--days` | days to train in this run | integer >= 1 | required |
| `--seed` | seed of the run | integer >= 0 | required |
| `--out` | checkpoint file to write (may be the same as `--resume`) | path in an existing folder | required |
| `--resume` | checkpoint to continue from | path | start fresh |
| `--alpha` | step size of a pair's first update | in (0, 1] | 0.5 (saved value when resuming) |
| `--half-life` | visits after which the step size halves | > 0, `inf` for a constant step | 50 (saved value when resuming) |
| `--epsilon` | probability of a random legal order | in [0, 1] | 0.2 (saved value when resuming) |

When resuming, `--fee` and `--seed` are required and must equal the saved values; `--alpha`,
`--half-life` and `--epsilon` may be left out, and if given they must equal the saved values.
