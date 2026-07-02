# group-split-leakage

A small, measurable demonstration of why **random train/validation splits are
dangerous when your rows come in groups** — and how
[`GroupShuffleSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
from scikit-learn fixes it.

## Why this matters

Many real datasets contain multiple rows per underlying entity:

- several captions for the same image,
- several scans or views of the same patient,
- several sessions from the same user.

Rows within a group are highly correlated (often near-duplicates in feature
space). If you split rows at random, the *same entity* lands in both the
training and the validation set. A flexible model can then memorise
entity-specific quirks and re-use them at validation time, so the validation
score is inflated relative to what the model will do on genuinely new
entities. That is **data leakage** at the split level, and it silently
overstates deployable performance.

The fix is *group-aware splitting*: first group rows by the leaking key
(image ID, patient ID, user ID), then send each **whole group** to either
train or validation. `GroupShuffleSplit` implements exactly this.

## What the demo shows

`group_split_demo.py` builds a synthetic dataset where each group shares a
latent feature vector plus a private, unpredictable "group effect" on the
target. It then trains the same random forest under three protocols:

| Protocol | What it estimates | Typical R² here |
|---|---|---|
| Random row split | leaky, inflated score | ~0.99 |
| `GroupShuffleSplit` | honest held-out-entity score | ~0.5–0.6 |
| Fresh, never-seen groups | ground-truth deployable score | ~0.5–0.6 |

The random split "beats" reality by a large margin; the group-aware split
tracks the fresh-group truth.

## Code map

| File | Purpose |
|---|---|
| `group_split_demo.py` | Main experiment: leaky vs. group-aware vs. fresh-group evaluation with a random forest |
| `toy_groupshufflesplit.py` | Minimal mechanics walkthrough of `GroupShuffleSplit` on an 8-row table |
| `requirements.txt` | numpy, pandas, scikit-learn |

```mermaid
flowchart LR
    D[Synthetic grouped dataset] --> R[Random row split]
    D --> G[GroupShuffleSplit]
    D --> F[Fresh groups seed=999]
    R --> M1[RandomForest] --> S1[Inflated R2]
    G --> M2[RandomForest] --> S2[Honest R2]
    F --> S3[Ground-truth R2]
    S1 -. compare .- S3
    S2 -. matches .- S3
```

## Run it

```bash
pip install -r requirements.txt
python toy_groupshufflesplit.py   # mechanics on a tiny table
python group_split_demo.py        # the leakage measurement
```

## Takeaways

- Randomly splitting grouped data leaks entity identity across the split.
- Group by whatever key correlates rows (image, patient, user, session) and
  split *groups*, not rows.
- If your validation score looks too good, check the split before the model.
