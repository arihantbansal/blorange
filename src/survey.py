"""The xkcd color survey: what color people meant by each name."""

from __future__ import annotations

import sqlite3
import subprocess
from dataclasses import dataclass

import numpy as np

from colors import srgb_to_cielab
from network import ROOT

DATA = ROOT / "data"
DATABASE = DATA / "survey.sqlite"
URL = "https://xkcd.com/color/colorsurvey.tar.gz"

QUERY = """
select a.colorname, a.r, a.g, a.b
from answers a join users u on a.user_id = u.id
where u.spamprob <= 0.5 and (u.colorblind is null or u.colorblind = 0)
"""
MIN_ANSWERS = 5
# Held-out names need enough answers for a stable mean to score against.
HELD_OUT_MIN_ANSWERS = 20
HELD_OUT_SHARE = 0.1


@dataclass(frozen=True)
class Survey:
    lab: dict[str, np.ndarray]  # each name's mean color
    answers: dict[str, int]
    train: list[str]
    held_out: list[str]


def download() -> None:
    """Fetch the survey (84 MB) and load it into SQLite (350 MB)."""
    DATA.mkdir(exist_ok=True)
    dump = "mainsurvey_sqldump.txt"
    partial = DATABASE.with_suffix(".partial")
    partial.unlink(missing_ok=True)
    fetch = f"curl -fsSL {URL} | tar -xzOf - {dump} | sqlite3 {partial.name}"
    subprocess.run(["bash", "-o", "pipefail", "-c", fetch], cwd=DATA, check=True)
    partial.rename(DATABASE)


def load() -> Survey:
    if not DATABASE.exists():
        download()
    with sqlite3.connect(DATABASE) as db:
        rows = db.execute(QUERY).fetchall()

    index: dict[str, int] = {}
    ids = np.array([index.setdefault(r[0].strip().lower(), len(index)) for r in rows])
    rgb = np.array([r[1:] for r in rows], dtype=float)
    names = np.array(list(index), dtype=object)
    counts = np.bincount(ids, minlength=len(names))
    usable = np.array([len(n) > 2 and not any(c.isnumeric() for c in n) for n in names])

    stable = names[usable & (counts >= HELD_OUT_MIN_ANSWERS)]
    size = int(len(stable) * HELD_OUT_SHARE)
    held_out = set(np.random.default_rng(0).choice(stable, size, replace=False).tolist())

    kept = usable & (counts >= MIN_ANSWERS)
    sums = np.stack([np.bincount(ids, rgb[:, c], len(names)) for c in range(3)], axis=1)
    lab = srgb_to_cielab(sums[kept] / counts[kept, None] / 255)
    kept_names = names[kept].tolist()
    return Survey(
        lab=dict(zip(kept_names, lab)),
        answers=dict(zip(kept_names, counts[kept].tolist())),
        train=[n for n in kept_names if n not in held_out],
        held_out=sorted(held_out),
    )
