"""Uni-Mol2 before and after size-uniform batching.

The shipped `unimol_tools` pads each batch to its longest molecule and leaves the
padded positions unmasked, so a molecule's embedding depends on the other
molecules in its batch. This compares the original batched run against embeddings
computed one molecule at a time.
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from rdkit import Chem, RDLogger
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ampc200k as A

RDLogger.DisableLog("rdApp.*")
ROCS = "3d_similarity_ROCS"
BATCH_SIZE = 256        # the batch size of the original run, recovered from the data
SHIPPED = "Uni-Mol2 as shipped"
# The original batched run is kept only for this comparison, so it is registered
# here rather than in the shared space list.
A.SPACES[SHIPPED] = "unimol_164m_atom_padding"
C_MAJOR, C_MINOR, C_MARK = "#2B7BBA", "#D1495B", "#C0392B"


def panel_dims(ax, sd, ylim, title, note):
    dims = np.arange(len(sd))
    dom = int(np.argmax(sd))
    ax.plot(dims, sd, color="#1F4E79", linewidth=0.8)
    ax.fill_between(dims, 0, sd, color=C_MAJOR, alpha=0.45, linewidth=0)
    ax.plot([dom], [sd[dom]], "o", color=C_MARK, markersize=6)
    ax.annotate(f"dimension {dom}\ns.d. {sd[dom]:.1f}", xy=(dom, sd[dom]),
                xytext=(0.57, min(0.84, sd[dom] / ylim[1] + 0.10)),
                textcoords="axes fraction", fontsize=13, color=C_MARK,
                arrowprops=dict(arrowstyle="->", color=C_MARK, lw=1.0))
    ax.set_xlim(0, len(sd))
    ax.set_ylim(ylim)
    ax.set_xlabel("Embedding dimension", fontsize=15)
    ax.set_ylabel("Standard deviation across the library", fontsize=15)
    ax.set_title(title, fontsize=16)
    ax.text(0.03, 0.97, note, transform=ax.transAxes, ha="left", va="top",
            fontsize=13, bbox=dict(boxstyle="round", facecolor="white", alpha=0.88,
                                   edgecolor="gray"))


def panel_scatter(ax, y, d, padded, title, note, legend_loc):
    sc = dict(s=1.2, linewidths=0, rasterized=True, alpha=0.25)
    ax.scatter(y[padded], d[padded], color=C_MINOR, **sc)
    ax.scatter(y[~padded], d[~padded], color=C_MAJOR, **sc)
    ax.set_xlabel("ROCS combination similarity", fontsize=15)
    ax.set_ylabel("Uni-Mol2 Euclidean PED", fontsize=15)
    ax.set_title(title, fontsize=16)
    leg = ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=C_MAJOR,
               label=f"longest, so unpadded ({1 - padded.mean():.1%})"),
        Line2D([], [], marker="o", ls="", color=C_MINOR,
               label=f"shorter, so padded ({padded.mean():.1%})")],
        title="In its regular batch", fontsize=12, title_fontsize=12,
        loc=legend_loc, framealpha=0.85)
    leg.get_title().set_fontstyle("italic")
    ax.text(0.97, 0.97, note, transform=ax.transAxes, ha="right", va="top",
            fontsize=13, bbox=dict(boxstyle="round", facecolor="white", alpha=0.88,
                                   edgecolor="gray"))


def main(outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    df = A.aligned()
    y = df[ROCS].to_numpy()
    Xo, qo = A.load_library(SHIPPED), A.load_reference(SHIPPED)
    Xn, qn = A.load_library("Uni-Mol2 164m atom"), A.load_reference("Uni-Mol2 164m atom")
    do = np.linalg.norm(Xo - qo.reshape(1, -1), axis=1)
    dn = np.linalg.norm(Xn - qn.reshape(1, -1), axis=1)

    # Which molecules the original run padded, from the input file alone: a molecule
    # is unpadded when it is the longest in its batch. Nothing here uses the embeddings.
    order = df["idx__unimol_164m_atom_padding"].to_numpy()
    smiles = A._space_smiles("unimol_164m_atom_padding")
    na = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles])
    ismax = np.zeros(len(na), dtype=bool)
    for a in range(0, len(na), BATCH_SIZE):
        blk = na[a:a + BATCH_SIZE]
        ismax[a:a + BATCH_SIZE] = blk == blk.max()
    padded = ~ismax[order]

    sdo, sdn = Xo.std(0, ddof=1), Xn.std(0, ddof=1)
    share_o = sdo.max() ** 2 / (sdo ** 2).sum()
    share_n = sdn.max() ** 2 / (sdn ** 2).sum()
    ylim = (0.0, max(sdo.max(), sdn.max()) * 1.12)

    fig, ax = plt.subplots(2, 2, figsize=(12.4, 9.6))
    panel_dims(ax[0, 0], sdo, ylim, "A. Per-dimension spread, mixed-size batches",
               f"Widest dimension carries\n{share_o:.1%} of total variance")
    panel_dims(ax[0, 1], sdn, ylim, "B. Per-dimension spread, size-uniform batches",
               f"Widest dimension carries\n{share_n:.1%} of total variance")
    panel_scatter(ax[1, 0], y, do, padded, "C. PED and ROCS, mixed-size batches",
                  f"$r$ = {stats.pearsonr(do, y)[0]:+.3f}   "
                  f"$\\rho$ = {stats.spearmanr(do, y)[0]:+.3f}\n"
                  f"mean PED {do.mean():.1f}", "center right")
    panel_scatter(ax[1, 1], y, dn, padded, "D. PED and ROCS, size-uniform batches",
                  f"$r$ = {stats.pearsonr(dn, y)[0]:+.3f}   "
                  f"$\\rho$ = {stats.spearmanr(dn, y)[0]:+.3f}\n"
                  f"mean PED {dn.mean():.1f}", "lower left")
    fig.tight_layout()
    out = os.path.join(outdir, "unimol_padding.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
    print(f"Saved {out}")
    print(f"variance share {share_o:.4f} -> {share_n:.4f}; padded {padded.mean():.2%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outdir", type=str, default="./figs")
    main(p.parse_args().outdir)
