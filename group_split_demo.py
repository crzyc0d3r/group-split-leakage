"""Quantify the data leakage caused by randomly splitting grouped data.

Setup
-----
We build a synthetic dataset in which every *group* (think: one patient,
one image, one user) contributes several near-duplicate rows. Each group
also carries a private "group effect" that shifts the target but is NOT
predictable from the features -- a model can only get it right by
memorising rows from that specific group.

If we split rows at random, rows from the same group land on both sides
of the split. A flexible model then looks brilliant on validation while
actually having learned nothing transferable. Splitting by group
(sklearn's GroupShuffleSplit) removes that shortcut, and the validation
score drops to the honest, deployable level.

Run:
    python group_split_demo.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

FEATURES = ["x1", "x2", "x3", "x4"]


def make_grouped_dataset(n_groups=300, samples_per_group=5, seed=0):
    """Each group shares a latent vector; its rows are noisy near-duplicates."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        z = rng.normal(size=4)
        # Memorisable but not predictable from the features:
        group_effect = rng.normal(scale=1.0)
        signal = np.sin(z[0]) + z[1] ** 2 - z[2] + group_effect
        for _ in range(samples_per_group):
            x = z + rng.normal(scale=0.05, size=4)  # near-duplicate features
            y = signal + rng.normal(scale=0.05)
            rows.append([g, *x, y])
    return pd.DataFrame(rows, columns=["group", *FEATURES, "y"])


def fit_and_score(train_df, val_df):
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    model.fit(train_df[FEATURES], train_df["y"])
    return model, r2_score(val_df["y"], model.predict(val_df[FEATURES]))


def main():
    df = make_grouped_dataset(seed=0)

    # --- 1. Random row-level split (leaky) -------------------------------
    tr, va = train_test_split(df, test_size=0.25, random_state=0)
    _, r2_random = fit_and_score(tr, va)

    # --- 2. Group-aware split (honest) -----------------------------------
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    tr_idx, va_idx = next(gss.split(df, groups=df["group"]))
    tr_g, va_g = df.iloc[tr_idx], df.iloc[va_idx]
    overlap = set(tr_g["group"]) & set(va_g["group"])
    _, r2_group = fit_and_score(tr_g, va_g)

    # --- 3. Ground truth: brand-new groups never seen in any form --------
    model_full, _ = fit_and_score(df, df)
    fresh = make_grouped_dataset(seed=999)
    r2_fresh = r2_score(fresh["y"], model_full.predict(fresh[FEATURES]))

    print("Validation R^2 under three protocols")
    print("-" * 52)
    print(f"random row split (LEAKY)        : {r2_random:6.3f}")
    print(f"GroupShuffleSplit (honest)      : {r2_group:6.3f}"
          f"   group overlap: {len(overlap)} groups")
    print(f"fresh groups, never seen (truth): {r2_fresh:6.3f}")
    print()
    gap = r2_random - r2_fresh
    print(f"The random split overstates deployable performance by "
          f"{gap:.3f} R^2.")
    print("The group-aware estimate tracks the fresh-group truth closely.")


if __name__ == "__main__":
    main()
