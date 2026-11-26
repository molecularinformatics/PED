"""The three geometry diagnostics, shown for every reported embedding space.

One row per space, one column per diagnostic: the per-dimension mean and spread,
the distribution of embedding norms, and the distribution of distances from the
library to the reference ligand.  The three failures are not detected by the same
column, which is why all three checks are needed.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from matplotlib.ticker import MaxNLocator, NullFormatter
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ampc200k as A

SPACES = [
    ("GeoDiff 2D", "GeoDiff 2D"),
    ("GeoDiff 3D", "GeoDiff 3D"),
    ("MoLFormer", "MoLFormer"),
    ("MoleculeSDE 2D", "MoleculeSDE 2D"),
    ("MoleculeSDE 3D", "MoleculeSDE 3D"),
    ("Uni-Mol2", "Uni-Mol2 164m atom"),
]

C_BAND = "#5B8DB8"
C_LINE = "#1F4E79"
NORM_RATIO_MARK = 5.0
C_MARK = "#C0392B"
N_BINS = 100


def panel_dims(ax, x):
    """Per-dimension standard deviation: the part of a dimension that PED sees."""
    sd = x.std(0, ddof=1)
    dims = np.arange(len(sd))
    ax.plot(dims, sd, color=C_LINE, linewidth=0.7)
    ax.fill_between(dims, 0, sd, color=C_BAND, alpha=0.45, linewidth=0)

    v = sd ** 2
    share = v.max() / v.sum()
    ax.set_xlim(0, len(sd))
    ax.set_ylim(0.0, sd.max() * 1.22)
    ax.text(0.03, 0.95, f"max share = {share:.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85,
                      edgecolor="gray", linewidth=0.5))
    return share


def panel_norm(ax, x):
    """Kernel density of the embedding norms, on the same log axis as the distances."""
    nrm = np.linalg.norm(x, axis=1)
    med = np.median(nrm)
    p999 = np.percentile(nrm, 99.9)
    tail = p999 / med
    lo, hi = max(nrm.min(), 1e-6), nrm.max()
    rng = np.random.default_rng(0)
    sample = nrm if len(nrm) <= 20000 else nrm[rng.choice(len(nrm), 20000, replace=False)]
    grid = np.linspace(np.log10(lo), np.log10(hi), 512)
    dens = gaussian_kde(np.log10(sample))(grid)
    ax.plot(10 ** grid, dens, color=C_LINE, linewidth=1.0)
    ax.fill_between(10 ** grid, 0, dens, color=C_BAND, alpha=0.45, linewidth=0)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = np.geomspace(lo, hi, 4)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.3g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, dens.max() * 1.18)
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.axvline(med, color=C_LINE, lw=1.0, ls="--", label="median")
    ax.axvline(p999, color=C_MARK, lw=1.0, ls="-.", label="$p_{99.9}$")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.85, handlelength=1.8,
              borderpad=0.35, labelspacing=0.3)
    hot = tail > NORM_RATIO_MARK
    ax.text(0.03, 0.95, f"$p_{{99.9}}$/median = {tail:.2f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=11, color=C_MARK if hot else "black",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85,
                      edgecolor=C_MARK if hot else "gray", linewidth=0.5))
    return tail


def panel_dist(ax, x, ref):
    """Kernel density of the library-to-reference distances."""
    d = np.linalg.norm(x - ref.reshape(1, -1), axis=1)
    lo, hi = np.percentile(d, 0.5), np.percentile(d, 99.5)
    rng = np.random.default_rng(0)
    sample = d if len(d) <= 20000 else d[rng.choice(len(d), 20000, replace=False)]
    # The distance ranges differ by two orders of magnitude between spaces, so
    # the density is estimated over log distance and drawn on a log axis.
    grid = np.linspace(np.log10(lo), np.log10(hi), 512)
    dens = gaussian_kde(np.log10(sample))(grid)
    ax.plot(10 ** grid, dens, color=C_LINE, linewidth=1.0)
    ax.fill_between(10 ** grid, 0, dens, color=C_BAND, alpha=0.45, linewidth=0)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    # A log axis over a narrow range labels every minor tick; give it four of our own.
    ticks = np.geomspace(lo, hi, 4)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.3g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, dens.max() * 1.18)
    ax.yaxis.set_major_locator(MaxNLocator(3))
    return d


def main(outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(len(SPACES), 3, figsize=(12.5, 15.5))
    rows = []
    for i, (label, key) in enumerate(SPACES):
        x = A.load_library(key).astype(np.float64)
        ref = A.load_reference(key).astype(np.float64)
        s = panel_dims(axes[i, 0], x)
        t = panel_norm(axes[i, 1], x)
        panel_dist(axes[i, 2], x, ref)
        rows.append((label, x.shape[1], s, t))

        axes[i, 0].set_ylabel(f"{label}\nStandard deviation", fontsize=13)
        axes[i, 1].set_ylabel("Density", fontsize=13)
        axes[i, 2].set_ylabel("Density", fontsize=13)
        if i == len(SPACES) - 1:
            axes[i, 0].set_xlabel("Embedding dimension", fontsize=13)
            axes[i, 1].set_xlabel(r"Embedding norm $\|x\|$", fontsize=13)
            axes[i, 2].set_xlabel("Euclidean PED to reference", fontsize=13)
        for j in range(3):
            axes[i, j].tick_params(labelsize=11)

    axes[0, 0].set_title("Per-dimension spread", fontsize=14)
    axes[0, 1].set_title("Embedding norms", fontsize=14)
    axes[0, 2].set_title("Distances to the reference", fontsize=14)

    fig.tight_layout()
    out = os.path.join(outdir, "emb_diagnostics_grid.pdf")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=110, bbox_inches="tight")
    print(f"Saved {out}")
    print(f"\n{'space':18s} {'d':>5s} {'maxshare':>9s} {'p99.9/med':>10s}")
    for label, d, s, t in rows:
        print(f"{label:18s} {d:5d} {s:9.3f} {t:10.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outdir", type=str, default="./figs")
    main(p.parse_args().outdir)
