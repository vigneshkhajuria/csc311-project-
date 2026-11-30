"""Tuning curves, OOF confusion matrix and a deployment-size check for the selected forest.

python random_forest/figures.py
Uses only results/*.csv|json except the size check, which refits the frozen config on dev rows.
"""
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import LABELS, RESULTS, config_id, summarize

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6"})

s = summarize(pd.read_csv(RESULTS / "cv_results.csv"))
s = s[(s.profile == "default") & (s.seed == 42) & s.stage.isin(["grid", "extend", "baseline"])]

s = s.drop_duplicates("config", keep="first")
SEL = dict(n_estimators=300, max_depth=None, min_samples_leaf=1, max_features="log2")


def sweep(ax, key, order, labels, title):
    rows = []
    for v in order:
        rows.append(s[s.config == config_id({**SEL, key: v})].iloc[0])
    x = np.arange(len(order))
    for col, colour, name in (("train_f1", ORANGE, "Training"), ("val_f1", BLUE, "Validation")):
        mean = np.array([r[f"{col}_mean"] for r in rows]); sd = np.array([r[f"{col}_std"] for r in rows])
        ax.plot(x, mean, color=colour, lw=2, marker="o", ms=6, label=name)
        ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=.15, lw=0)
    sel = order.index(SEL[key])
    ax.axvline(sel, color=INK2, ls=":", lw=1)
    ax.set_xticks(x, labels); ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylim(.85, 1.0); ax.set_ylabel("Macro-F1 (mean ± fold SD)")


fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
sweep(axes[0, 0], "max_depth", [5, 10, 20, 30, None], ["5", "10", "20", "30", "None"], "Max depth")
sweep(axes[0, 1], "min_samples_leaf", [1, 2, 5, 10], ["1", "2", "5", "10"], "Min samples per leaf")
sweep(axes[1, 0], "max_features", [3, 5, "log2", 12, 16, "sqrt", 0.2],
      ["3", "5", "log2\n(8)", "12", "16", "sqrt\n(21)", "0.2d\n(~89)"], "Max features per split")
sweep(axes[1, 1], "n_estimators", [100, 300, 500, 1000], ["100", "300", "500", "1000"], "Number of trees")
axes[0, 0].legend(frameon=False, loc="lower right")
fig.suptitle("Random forest: one hyperparameter varied, others at the selected values "
             "(dotted line = selected)", x=.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig(RESULTS / "tuning_curves.png", dpi=150); plt.close(fig)

# OOF confusion matrix
ev = json.loads((RESULTS / "evaluation.json").read_text())
cm = np.array(ev["oof"]["confusion"])
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#1757ac"]))
ax.grid(False)
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > 120 else INK)
ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Development OOF confusion matrix (696 rows)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(RESULTS / "confusion_matrix_oof.png", dpi=150); plt.close(fig)

# Deployment size check: compact array export of the frozen dev-only forest.
import sys
from sklearn.ensemble import RandomForestClassifier
from common import FIXED, data
from preprocessing import SurveyPreprocessor
X, y, _, _ = data()
prep = SurveyPreprocessor().fit(X)
model = RandomForestClassifier(random_state=42, **FIXED, **SEL).fit(prep.transform(X), y)
arrays = {}
for k in ("children_left", "children_right", "feature", "threshold"):
    arrays[k] = np.concatenate([getattr(t.tree_, k) for t in model.estimators_])
arrays["children_left"] = arrays["children_left"].astype(np.int32)
arrays["children_right"] = arrays["children_right"].astype(np.int32)
arrays["feature"] = arrays["feature"].astype(np.int16)
values = np.concatenate([t.tree_.value[:, 0, :] for t in model.estimators_])
arrays["value"] = values.astype(np.float32)
arrays["offsets"] = np.cumsum([0] + [t.tree_.node_count for t in model.estimators_]).astype(np.int64)
buf = io.BytesIO(); np.savez_compressed(buf, **arrays)
size = {"nodes": int(len(values)), "compressed_npz_bytes": buf.getbuffer().nbytes}
(RESULTS / "size_check.json").write_text(json.dumps(size, indent=2))
print(size)
