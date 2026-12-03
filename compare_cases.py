import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

CONF = 0.99
EP, ER = 'Euclidean Original - Protected', 'Euclidean Original - Reconstructed'
HP, HR = 'Hausdorff Original - Protected', 'Hausdorff Original - Reconstructed'
JP, JR = 'Jaccard Original - Protected', 'Jaccard Original - Reconstructed'


def ci(a) -> (float, float):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return float(a.mean()) if len(a) else np.nan, 0.
    return float(a.mean()), float(st.sem(a) * st.t.ppf((1 + CONF) / 2., len(a) - 1))


def fmt(m, h, unit=''):
    return f"{m:8.2f}{unit} +- {h:.2f}"


def load(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.is_dir():
        p = p / 'results.csv'
    df = pd.read_csv(p)
    df['e_imp'] = 100. * (df[EP] - df[ER]) / df[EP].abs()
    df['h_imp'] = 100. * (df[HP] - df[HR]) / df[HP].abs()
    return df


def is_paired(a: pd.DataFrame, b: pd.DataFrame) -> (bool, pd.DataFrame, pd.DataFrame):
    """Same protected trajectories in the same order/folds? Then the 'Original - Protected' columns match."""
    if 'Trajectory ID' in a and 'Trajectory ID' in b:
        a2 = a.set_index('Trajectory ID')
        b2 = b.set_index('Trajectory ID')
        common = a2.index.intersection(b2.index)
        a2, b2 = a2.loc[common], b2.loc[common]
    elif len(a) == len(b):
        a2, b2 = a, b
    else:
        return False, a, b
    ok = len(a2) > 0 and np.allclose(a2[EP].to_numpy(), b2[EP].to_numpy(), rtol=1e-6) \
        and (a2['Fold'].to_numpy() == b2['Fold'].to_numpy()).all()
    return ok, a2, b2


def main(args):
    if not args:
        print(__doc__)
        sys.exit(1)
    runs = []
    for arg in args:
        label, path = arg.split('=', 1) if '=' in arg else (Path(arg).name, arg)
        runs.append((label, load(path)))

    print(f"\n Attack performance (mean +- {int(CONF * 100)}% CI over trajectories)")
    print(f"{'case':<12}{'n':>8}  {'Euclid. reduction':>20}  {'Hausd. reduction':>20}  "
          f"{'Euclid. recon [m]':>22}  {'Jaccard prot->recon':>20}")
    for label, df in runs:
        jacc = f"{df[JP].mean():.3f} -> {df[JR].mean():.3f}" if JP in df else 'n/a'
        print(f"{label:<12}{len(df):>8}  {fmt(*ci(df['e_imp']), '%'):>20}  {fmt(*ci(df['h_imp']), '%'):>20}  "
              f"{fmt(*ci(df[ER]), 'm'):>22}  {jacc:>20}")

    print("\n Per-fold Euclidean reduction %")
    for label, df in runs:
        per_fold = df.groupby('Fold')['e_imp'].mean().round(1).tolist()
        print(f"{label:<12}{per_fold}")

    ref_label, ref = runs[0]
    print(f"\n Comparison against reference '{ref_label}'")
    for label, df in runs[1:]:
        paired, a, b = is_paired(ref, df)
        if paired:
            d_e = b[ER].to_numpy() - a[ER].to_numpy()  # < 0 means `label` reconstructs closer to the truth
            d_h = b[HR].to_numpy() - a[HR].to_numpy()
            p_e = st.wilcoxon(d_e).pvalue if np.any(d_e != 0) else 1.0
            p_h = st.wilcoxon(d_h).pvalue if np.any(d_h != 0) else 1.0
            print(f"{label} vs {ref_label}: PAIRED on {len(a)} identical protected trajectories")
            print(f"   Euclidean error change: {fmt(*ci(d_e), 'm')}, "
                  f"better for {100 * np.mean(d_e < 0):.1f}% of trajectories, Wilcoxon p = {p_e:.2g}")
            print(f"   Hausdorff error change: {fmt(*ci(d_h), 'm')}, "
                  f"better for {100 * np.mean(d_h < 0):.1f}% of trajectories, Wilcoxon p = {p_h:.2g}")
        else:
            m1, h1 = ci(ref['e_imp'])
            m2, h2 = ci(df['e_imp'])
            p = st.mannwhitneyu(ref['e_imp'].dropna(), df['e_imp'].dropna()).pvalue
            print(f"{label} vs {ref_label}: NOT paired (different protected data or folds); "
                  f"Euclid. reduction {m2:.2f}% vs {m1:.2f}% (diff {m2 - m1:+.2f} pp), Mann-Whitney p = {p:.2g}")


if __name__ == '__main__':
    main(sys.argv[1:])
