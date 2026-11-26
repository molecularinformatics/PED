"""Effect of embedding transformations on the distance-to-similarity correlations.

Compares raw embeddings against mean-centering and standardization, with all
statistics taken from the library alone. Rescaling makes a distance depend on the
surrounding database, which is why the pipeline does not apply it; this measures
what that choice costs. Prints the rows of the two scaling tables.
"""

from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

import ampc200k as A

EPS = 1e-8

# Modes as the tables name them, in column order.
MODES = {"raw": "Raw", "center": "Centered", "zscore": "Standardized"}

# Rows of the scaling tables, in the order they appear there.
TABLE_SPACES = ["MoLFormer", "GeoDiff 3D", "GeoDiff 2D",
                "MoleculeSDE 2D", "MoleculeSDE 3D", "Uni-Mol2 164m atom"]
ROW_LABEL = {"Uni-Mol2 164m atom": "Uni-Mol2"}


def fit_transform(x: np.ndarray, ref: np.ndarray, mode: str):
    """Return (library, reference) under ``mode``; statistics from the library only."""
    if mode == "raw":
        return x, ref

    mu = x.mean(axis=0, keepdims=True)
    if mode == "center":
        # Leaves Euclidean PED unchanged, since mu cancels in the difference.
        return x - mu, (ref[None, :] - mu).ravel()

    if mode == "zscore":
        sd = np.clip(x.std(axis=0, keepdims=True), EPS, None)
        return (x - mu) / sd, ((ref[None, :] - mu) / sd).ravel()

    raise ValueError(f"unknown mode {mode!r}")


def correlations(x: np.ndarray, ref: np.ndarray, df: pd.DataFrame) -> Dict[str, float]:
    xn = A.l2_normalize(x)
    rn = ref / max(np.linalg.norm(ref), EPS)
    d = {"cosine": 1.0 - xn @ rn,
         "euclidean": np.linalg.norm(x - ref[None, :], axis=1)}
    out: Dict[str, float] = {}
    for sim_label, col in A.SIMILARITY_COLS.items():
        y = df[col].to_numpy(float)
        ok = np.isfinite(y)
        for dist_label, dv in d.items():
            out[f"pearson|{dist_label}|{sim_label}"] = float(
                stats.pearsonr(dv[ok], y[ok])[0])
            out[f"spearman|{dist_label}|{sim_label}"] = float(
                stats.spearmanr(dv[ok], y[ok])[0])
    return out


def latex_rows(out: pd.DataFrame, cols: List[str], spaces: List[str]) -> None:
    for space in spaces:
        sub = out[out.space == space].set_index("mode")
        vals = " & ".join(f"${sub.loc[m, c]:+.3f}$" for c in cols for m in MODES)
        print(f"{ROW_LABEL.get(space, space)} & {vals} \\\\")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_sample", type=int, default=0,
                    help="0 uses all 199,770 molecules; a smaller number subsamples")
    ap.add_argument("--spaces", nargs="*", default=None,
                    help="default: the spaces the scaling tables report")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "out"))
    args = ap.parse_args()

    rows = (np.arange(len(A.aligned())) if args.n_sample <= 0
            else A.subsample(args.n_sample, seed=args.seed))
    df = A.aligned().iloc[rows]
    spaces = args.spaces or TABLE_SPACES
    print(f"{len(rows)} molecules, {len(spaces)} spaces, modes={list(MODES)}\n")

    records: List[Dict] = []
    for space in spaces:
        x0 = A.load_library(space, rows)
        r0 = A.load_reference(space)
        for mode in MODES:
            x, r = fit_transform(x0, r0, mode)
            rec = {"space": space, "mode": mode, "dim": x.shape[1]}
            rec.update(correlations(x, r, df))
            records.append(rec)
        print(f"  {space:20s} done", flush=True)
        del x0

    out = pd.DataFrame(records)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "scale_sensitivity.csv")
    out.to_csv(path, index=False)

    combo = "ROCS combination"
    header = ("Embedding space & " + " & ".join(MODES.values())
              + " & " + " & ".join(MODES.values()) + r" \\")

    print("\n=== tab:scaling_pearson (Euclidean then cosine PED vs ROCS combination) ===")
    print(header)
    latex_rows(out, [f"pearson|euclidean|{combo}", f"pearson|cosine|{combo}"], spaces)

    print("\n=== tab:scaling_rank (Spearman, Euclidean then cosine) ===")
    print(header)
    latex_rows(out, [f"spearman|euclidean|{combo}", f"spearman|cosine|{combo}"], spaces)

    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
