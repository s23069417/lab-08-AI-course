"""The checkpoint file: one JSON document, versioned and protected by a checksum.

Layout:
    {"format": "shoplearn-checkpoint", "version": 1,
     "sha256": "<hex digest of the canonical JSON of payload>",
     "payload": {"settings": {...}, "trainer": {...}}}

Floats that must survive bit for bit (alpha, half_life, epsilon and every entry of q) are
stored with float.hex, which is exact and also covers inf and -inf. A file is written to a
temporary file in the same folder and then renamed, so a crash never leaves a half-written
checkpoint under the target name.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from shoplearn.trainer import Settings, Trainer

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read: missing, damaged or of an unknown version."""


# --- trainer <-> plain JSON values ------------------------------------------------------------

def settings_to_dict(s: Settings) -> dict:
    return {"fee": s.fee, "seed": s.seed, "alpha": s.alpha.hex(),
            "half_life": s.half_life.hex(), "epsilon": s.epsilon.hex()}


def settings_from_dict(d: dict) -> Settings:
    return Settings(fee=int(d["fee"]), seed=int(d["seed"]), alpha=float.fromhex(d["alpha"]),
                    half_life=float.fromhex(d["half_life"]),
                    epsilon=float.fromhex(d["epsilon"]))


def trainer_to_dict(t: Trainer) -> dict:
    """Everything the next day of training depends on."""
    return {
        "days_trained": t.days_trained,
        "state": t.state,
        "q": [[float(x).hex() for x in row] for row in t.q],
        "visits": [[int(x) for x in row] for row in t.visits],
        "env": t.env.get_state(),
        "agent_rng": t.agent_rng.bit_generator.state,
    }


def trainer_from_dict(settings: Settings, data: dict) -> Trainer:
    """Rebuild a trainer saved by trainer_to_dict; ValueError if it is not consistent."""
    t = Trainer(settings)
    q = np.array([[float.fromhex(x) for x in row] for row in data["q"]], dtype=float)
    visits = np.array(data["visits"], dtype=float)
    days, state = int(data["days_trained"]), int(data["state"])
    t.env.set_state(data["env"])
    rng = np.random.default_rng(0)
    rng.bit_generator.state = data["agent_rng"]
    if q.shape != t.mask.shape or visits.shape != t.mask.shape:
        raise ValueError(f"the saved table has shape {q.shape}, expected {t.mask.shape}")
    if not np.isneginf(q[~t.mask]).all() or not np.isfinite(q[t.mask]).all():
        raise ValueError("the saved table has wrong values on legal or illegal orders")
    if days < 0 or (visits < 0).any() or visits.sum() != days:
        raise ValueError("the saved visit counts do not add up to the days trained")
    if state != t.env.get_state()["stock"]:
        raise ValueError("the saved agent state does not match the saved shop")
    t.q, t.visits, t.days_trained, t.state, t.agent_rng = q, visits, days, state, rng
    return t


# --- the file ---------------------------------------------------------------------------------

def _canonical(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save(trainer: Trainer, path) -> None:
    """Write trainer to path atomically."""
    payload = {"settings": settings_to_dict(trainer.settings),
               "trainer": trainer_to_dict(trainer)}
    doc = {"format": FORMAT, "version": VERSION,
           "sha256": hashlib.sha256(_canonical(payload)).hexdigest(), "payload": payload}
    target = Path(path)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path) -> Trainer:
    """Read a checkpoint written by save. Raises CheckpointError with a message for the user."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint {path} is damaged (not complete JSON)") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    if doc.get("version") != VERSION:
        raise CheckpointError(f"checkpoint {path} has format version {doc.get('version')!r}; "
                              f"this program reads version {VERSION}")
    payload = doc.get("payload")
    try:
        digest = hashlib.sha256(_canonical(payload)).hexdigest()
    except (TypeError, ValueError):
        digest = None
    if digest != doc.get("sha256"):
        raise CheckpointError(f"checkpoint {path} is damaged (checksum does not match)")
    try:
        return trainer_from_dict(settings_from_dict(payload["settings"]), payload["trainer"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint {path} is damaged: {exc}") from None
