"""Where the generation data is, and how to read one arm of it.

Two sources:

``runs``    the raw run output, one directory per generator, each holding
            ``scaffold_memory/`` with one CSV per reward and ``top1k_boltz.csv``.
            Set PED_GENERATION_RESULTS to point at it.

``zenodo``  the deposited files, ``top5k_<generator>.csv`` and
            ``boltz2_top1k_<generator>.csv``, one row per molecule with a
            ``Method`` column. Set PED_GENERATION_SOURCE=zenodo and
            PED_ZENODO_DIR.

The deposited files hold the top 5,000 of each arm, so analyses over every
generated molecule run only against ``runs``; those call ``load_arm`` with
``full_run=True`` and get a clear error under ``zenodo``.
"""

import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = Path(os.environ.get("PED_GENERATION_RESULTS",
                                   REPO_ROOT / "results" / "generation"))
ZENODO_DIR = Path(os.environ.get("PED_ZENODO_DIR", REPO_ROOT / "Zenodo"))
OUT_DIR = Path(os.environ.get("PED_GENERATION_FIGS", REPO_ROOT / "figs"))
SOURCE = os.environ.get("PED_GENERATION_SOURCE", "runs").lower()

if SOURCE not in ("runs", "zenodo"):
    raise SystemExit(f"PED_GENERATION_SOURCE must be 'runs' or 'zenodo', not {SOURCE!r}")

# Reward name used in the paper -> the suffix of its run file.
REWARDS = {
    "ROSHAMBO2": "roshambo2",
    "ECFP4": "ecfp4",
    "GeoDiff 2D": "geodiff_2d",
    "GeoDiff 3D": "geodiff_3d",
    "GeoDiff Concat": "geodiff_concat",
    "MoLFormer": "molformer",
}


def _harmonise(df):
    """One spelling for the columns the two sources disagree on."""
    if "smiles" in df.columns and "SMILES" not in df.columns:
        df = df.rename(columns={"smiles": "SMILES"})
    if "score" in df.columns and "total_score" not in df.columns:
        df = df.rename(columns={"score": "total_score"})
    return df


def arm_path(model_key, reward):
    """The file an arm is read from, for messages and existence checks."""
    if SOURCE == "runs":
        return RESULTS_ROOT / model_key / "scaffold_memory" / f"{model_key}_{REWARDS[reward]}.csv"
    return ZENODO_DIR / f"top5k_{model_key}.csv"


def load_arm(model_key, reward, full_run=False):
    """Generated molecules for one generator and reward."""
    if SOURCE == "zenodo" and full_run:
        raise SystemExit(
            f"{model_key}/{reward}: this analysis needs every generated molecule, "
            "and the deposited files hold the top 5,000 of each arm. "
            "Run it with PED_GENERATION_SOURCE=runs against the run output."
        )
    p = arm_path(model_key, reward)
    if not p.exists():
        raise FileNotFoundError(p)
    df = _harmonise(pd.read_csv(p))
    if SOURCE == "zenodo":
        df = df[df["Method"] == reward].drop(columns=["Method"]).reset_index(drop=True)
        if df.empty:
            raise SystemExit(f"{p} has no rows with Method == {reward!r}")
    return df


def boltz_path(model_key):
    if SOURCE == "runs":
        return RESULTS_ROOT / model_key / "scaffold_memory" / "top1k_boltz.csv"
    return ZENODO_DIR / f"boltz2_top1k_{model_key}.csv"


def load_boltz(model_key):
    """Top 1,000 per reward with the Boltz-2 predicted affinity."""
    p = boltz_path(model_key)
    if not p.exists():
        raise FileNotFoundError(p)
    return _harmonise(pd.read_csv(p))
