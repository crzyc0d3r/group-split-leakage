"""Minimal GroupShuffleSplit walkthrough on a tiny hand-made table.

Shows the mechanics: every row of a group travels together, so a group
ends up entirely in train or entirely in validation -- never both.

Run:
    python toy_groupshufflesplit.py
"""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

df = pd.DataFrame(
    {
        "x1": [1, 2, 3, 4, 5, 6, 7, 8],
        "x2": [10, 20, 30, 40, 50, 60, 70, 80],
        "y": [0, 1, 0, 1, 0, 1, 0, 1],
        "group": ["A", "A", "A", "B", "B", "C", "C", "C"],
    }
)

print("Full dataset:")
print(df, "\n")

gss = GroupShuffleSplit(n_splits=1, test_size=0.34, random_state=7)
train_idx, test_idx = next(gss.split(df[["x1", "x2"]], df["y"], groups=df["group"]))

print("Train rows (groups stay intact):")
print(df.iloc[train_idx], "\n")
print("Validation rows:")
print(df.iloc[test_idx], "\n")

print("Train groups:", sorted(df.iloc[train_idx]["group"].unique()))
print("Val groups  :", sorted(df.iloc[test_idx]["group"].unique()))
assert not set(df.iloc[train_idx]["group"]) & set(df.iloc[test_idx]["group"])
print("No group appears on both sides: no leakage.")
