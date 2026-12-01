"""Table 6 numbers for the six-arm scaffold-balanced top-500 comparison.

Adds to table_boltz_all.py: the ECFP4 arm, the mean ECFP4 Tanimoto to the BTK
reference ligand, and a check that inserting ECFP4 leaves the four published
Holm-adjusted p-values of each model unchanged.
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import TanimotoSimilarity
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
from paths import AFFINITY_SCORE, boltz_path, read_boltz, OUT_DIR

RDLogger.DisableLog("rdApp.*")

MODEL_TITLES = ["REINVENT", "LibINVENT", "SynFormer"]
MODEL_KEYS = {"REINVENT": "reinvent", "LibINVENT": "libinvent", "SynFormer": "synformer"}
METHOD_ORDER = ["ROSHAMBO2", "ECFP4", "GeoDiff 2D", "GeoDiff 3D", "GeoDiff Concat", "MoLFormer"]
REF_SMILES = "C/C=C/C(=O)N[C@H]1CCCN(c2c(F)cc(C(N)=O)c3[nH]c(C)c(C)c23)C1"

y_col = AFFINITY_SCORE
scaffold_col = "ScaffoldRingsLinkersSMILES"
sample_n = 500
random_state = 42

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, countSimulation=False)
_ref_fp = _gen.GetFingerprint(Chem.MolFromSmiles(REF_SMILES))


def balanced_sample_across_scaffolds(sub_df, scaffold_col, sample_n=500, random_state=42):
    """Round-robin one molecule per scaffold until sample_n rows are taken."""
    groups = {s: g.sample(frac=1, random_state=random_state).reset_index(drop=True)
              for s, g in sub_df.groupby(scaffold_col)}
    scaffold_names = sorted(groups.keys())
    pointers = {s: 0 for s in scaffold_names}
    sampled_rows = []
    target_n = min(sample_n, len(sub_df))
    while len(sampled_rows) < target_n:
        added = 0
        for s in scaffold_names:
            ptr, g = pointers[s], groups[s]
            if ptr < len(g):
                sampled_rows.append(g.iloc[[ptr]])
                pointers[s] += 1
                added += 1
                if len(sampled_rows) >= target_n:
                    break
        if added == 0:
            break
    if not sampled_rows:
        return sub_df.iloc[0:0].copy()
    return pd.concat(sampled_rows, ignore_index=True)


def cliffs_delta(x, y):
    diff = np.asarray(x)[:, None] - np.asarray(y)[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def mean_tc(smiles):
    vals = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        vals.append(TanimotoSimilarity(_gen.GetFingerprint(m), _ref_fp))
    return float(np.mean(vals)), len(vals)


rows = []
for model in MODEL_TITLES:
    path = str(boltz_path(MODEL_KEYS[model]))
    df = read_boltz(path)
    df = df.dropna(subset=["Method", y_col, scaffold_col])
    df = df[df["Method"].isin(METHOD_ORDER)].copy()

    sampled = {m: balanced_sample_across_scaffolds(df[df["Method"] == m].copy(),
                                                   scaffold_col, sample_n, random_state)
               for m in METHOD_ORDER}
    ref_vals = sampled["ROSHAMBO2"][y_col].to_numpy()

    raw_p = {m: float(ttest_ind(ref_vals, sampled[m][y_col].to_numpy(),
                                alternative="two-sided", equal_var=False).pvalue)
             for m in METHOD_ORDER if m != "ROSHAMBO2"}

    # Holm over all five comparisons, and over the four published ones, to show
    # whether adding ECFP4 moves any published adjusted p-value.
    keys5 = list(raw_p.keys())
    adj5 = dict(zip(keys5, multipletests([raw_p[m] for m in keys5], alpha=0.05, method="holm")[1]))
    keys4 = [m for m in keys5 if m != "ECFP4"]
    adj4 = dict(zip(keys4, multipletests([raw_p[m] for m in keys4], alpha=0.05, method="holm")[1]))

    for m in METHOD_ORDER:
        v = sampled[m][y_col].to_numpy()
        tc, n_tc = mean_tc(sampled[m]["SMILES"].tolist())
        rows.append({
            "Model": model, "Method": m, "n": len(v),
            "mean": np.mean(v), "std": np.std(v, ddof=1),
            "tc_mean": tc, "n_tc": n_tc,
            "raw_p": raw_p.get(m, np.nan),
            "p_holm5": adj5.get(m, np.nan), "p_holm4": adj4.get(m, np.nan),
            "delta": np.nan if m == "ROSHAMBO2" else cliffs_delta(v, ref_vals),
        })

out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
out_path = OUT_DIR / "table6_six_arm.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(out_path, index=False)
print(f"\nwrote {out_path}")

print("\n=== published p-values: Holm over 5 vs over 4 comparisons ===")
chk = out[out.Method != "ROSHAMBO2"].copy()
chk["moves"] = np.where(chk.Method == "ECFP4", "-",
                        np.where(np.isclose(chk.p_holm5, chk.p_holm4, rtol=1e-12), "same", "CHANGED"))
print(chk[["Model", "Method", "raw_p", "p_holm4", "p_holm5", "moves"]].to_string(
    index=False, float_format=lambda v: f"{v:.3g}"))
