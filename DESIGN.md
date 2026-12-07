cat > DESIGN.md <<'EOF'
# Design notes

## 1. What the program remembers and what it recomputes

| State | Saved in the checkpoint or recomputed |
|---|---|
| Q-table `q` (11×11, `-inf` on orders that do not fit) | saved, every float as `float.hex` (exact, keeps `-inf`) |
| visit counts per (stock, order), which set the step size `alpha / (1 + n / half_life)` | saved |
| shop: stock on the shelf, day within the 100-day episode, demand generator state (`InventoryEnv.get_state()`) | saved |
| agent's exploration generator state (PCG64 bit-generator state) | saved |
| the agent's current state (stock) | saved; checked against the saved shop on load |
| settings: fee, seed, alpha, half-life, epsilon; `days_trained` | saved |
| shop parameters (`ShopParams`), legality mask | recomputed from the fee |
| greedy policy, score, optimum (value iteration), `q_sha256` | recomputed by `evaluate` |

**Why not save only fee, seed and the day count and replay them?** Replaying would give the
same table, but resuming would cost as much time as all earlier sessions together, so the
program would not really remember anything; the assignment forbids it. Replay would also
silently depend on the exact code and numpy version used in earlier sessions. Saving the
state makes resuming cost the same whatever the number of days already trained, and the file
says what the agent knows. The test `test_resume_does_not_replay_old_days` checks that a
resume after 5000 days calls `env.step` only 10 times for 10 new days.

Evidence that resuming is exact: with fee 200 and seed 1, 1234 + 1766 days through a
checkpoint and 3000 days in one go both print `q_sha256` `7ba4d3f10e32…` and
`score` 5317.84, `optimum` 6065.48, `regret` 747.64.

## 2. Tools and storage

| Need | Choice | One alternative | Reason |
|---|---|---|---|
| Checkpoint format | JSON with `format`, `version` and a SHA-256 of the payload; floats as `float.hex`; atomic write (temp file + `os.replace`) | `pickle` | JSON is readable and safe to load; pickle can run code from a file and is tied to Python internals. The version field lets the program refuse a format it does not know; the checksum catches damage that still parses as JSON; the atomic write means `--out` may equal `--resume` without risk. |
| Command-line library | `argparse` (standard library) with a validator per argument | `click` | No extra dependency; `type=` validators reject out-of-range values, and a custom `error()` gives one line and exit code 2. |
| Test tool | `pytest` | `unittest` | Parametrised tests cover many day splits, damaged files and bad arguments with little code; `tmp_path` keeps checkpoints out of the repository. |
| Dependency pinning | `requirements.txt` with exact `==` versions, including pytest's own dependencies | `uv` with `uv.lock` | One `pip install -r requirements.txt` in a fresh Python 3.12 environment reproduces the setup, with no extra tool on the marker's machine. |
| CI | GitHub Actions, Ubuntu and macOS, Python 3.12: tests plus a train/resume/evaluate smoke test | GitLab CI | The repository is on GitHub; macOS is included because the reference solution ran on a Mac. |

## 3. Failure behaviour

| Failure | How the program handles it | Test |
|---|---|---|
| checkpoint missing | `CheckpointError` → "checkpoint not found", exit 2, no `--out` | `test_missing_checkpoint_is_an_error`, `test_missing_checkpoint_raises_checkpoint_error` |
| checkpoint truncated, empty or not JSON | JSON parse fails → "damaged (not complete JSON)", exit 2 | `test_damaged_checkpoint_is_an_error`, `test_bad_checkpoint_raises_checkpoint_error` |
| checkpoint valid JSON but altered | SHA-256 does not match → "damaged (checksum does not match)", exit 2 | same, case `flip` |
| a JSON file that is not a checkpoint | "is not a shoplearn checkpoint", exit 2 | same, case `other_json` |
| unknown format version | "has format version 99; this program reads version 1", exit 2 | `test_unknown_version_is_an_error` |
| argument missing or out of range (fee, days, seed, alpha, half-life, epsilon, n-seeds; also `nan`) | argparse validator → one line, exit 2 | `test_bad_train_arguments`, `test_bad_compare_arguments` |
| resume with fee, seed, alpha, half-life or epsilon not matching the file | "does not match the checkpoint", exit 2, `--out` not written or left unchanged | `test_resume_mismatch_is_an_error_and_writes_nothing`, `test_failed_resume_leaves_out_untouched` |
| `--out` in a folder that does not exist | checked before training, exit 2 | `test_out_in_missing_folder_is_an_error` |

**One failure that is not handled:** two `train` commands writing the same `--out` at the
same time. Each write is atomic, so the file is never corrupt, but the run that finishes
last silently replaces the other's days. Handling it would take a lock file next to the
checkpoint (created exclusively at start, removed at the end) and an error when the lock is
already held.

## 4. AI-use declaration

I used **Claude (Anthropic)** . It generated the code of `shoplearn/` (learners,
trainer, checkpoint, command line), the tests in `tests/`, the CI workflow  and explained each part. I created the repository from
the template, ran every step on my own computer, checked that the tests pass and that a
split run gives the same `q_sha256` as one run, and made the commits myself step by step.
`lab08_core.py` is the instructor's file, unchanged.
EOF

git add README.md DESIGN.md
git commit -m "Replace assignment text with project README; fill in DESIGN.md"
git push
