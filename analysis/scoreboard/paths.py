"""Where the analysis reads from — this repo's own ``logs/``.

Both sides of the comparison live in one tree, at the paths the runners write:

- ``logs/{benchmark}/{baseline}/…`` — the baselines (``evals/baselines/_common.py``)
- ``logs/r3con/<run-folder>/``      — R3Con (``evals/r3con/pipeline/settings.py``)
- ``logs/r3con-rounds/<run-folder>/`` — the summary-rounds study (no-structuring answers per round)
- ``logs/default-hparams/<benchmark>/<baseline>/`` — default-hyperparameter baseline validation runs

So a baseline you re-run lands beside the shipped run rather than somewhere new, and the
analysis picks it up with no configuration.
"""
from __future__ import annotations

from pathlib import Path

# Figures are written here as PDF (vector, for the paper) with a PNG alongside as a check
# render. Edit this one line to send them somewhere else.
FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"


def repo_root() -> Path:
    """The repo root — the nearest ancestor holding ``pyproject.toml``."""
    here = Path(__file__).resolve()
    for d in here.parents:
        if (d / "pyproject.toml").is_file():
            return d
    return here.parent.parent.parent


def logs_dir() -> Path:
    """``<repo>/logs/`` — one directory per benchmark (each holding one per baseline), with
    R3Con's own ``r3con/`` beside them; that one is skipped by name when the baselines are
    scanned, see :data:`scoreboard.load.NON_BENCHMARK_DIRS`."""
    return repo_root() / "logs"


def method_logs() -> Path:
    """R3Con's root: one opaque run-folder per task."""
    return logs_dir() / "r3con"


def round_study_logs() -> Path:
    """The summary-rounds study: no-structuring answers per round N, one chain of run folders
    per task and model (see :func:`scoreboard.load.load_round_study`)."""
    return logs_dir() / "r3con-rounds"


def default_hparams_logs() -> Path:
    """Default-hyperparameter baseline validation runs on CorpusQA financial_en
    (see :func:`scoreboard.load.load_default_hparams`)."""
    return logs_dir() / "default-hparams"
