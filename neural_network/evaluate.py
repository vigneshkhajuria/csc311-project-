"""Reproduce development OOF metrics and figures for the selected configuration."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from data_split import LABELS
from neural_network.train import BASELINE, DevelopmentCV, MLPConfig, RESULTS, score, summarize


def oof_metrics(y, probabilities):
    predictions = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predictions, labels=LABELS, zero_division=0,
    )
    return {
        **score(y, probabilities),
        "rows": len(y),
        "class_order": LABELS,
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(y, predictions, labels=LABELS).tolist(),
    }


def save_figure(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def plot_comparisons(summary, rows, metadata, out):
    settings = rows.loc[rows.seed == metadata["seed"]].drop_duplicates("config_id").set_index("config_id")
    fields = ["architecture", "requested_epochs", "profile", "alpha"]
    summary = summary.loc[summary.seed == metadata["seed"]].set_index("config_id").join(settings[fields])
    summary["architecture"] = summary.architecture.map(
        lambda value: " × ".join(map(str, json.loads(value)))
    )
    comparisons = [
        ("architecture", "architecture_comparison", "Hidden layer widths"),
        ("duration", "training_duration", "Requested epochs"),
        ("preprocessing", "preprocessing_comparison", "Preprocessing profile"),
    ]
    for stage, filename, xlabel in comparisons:
        block = summary.loc[metadata["chart_ids"][stage]]
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        if stage == "duration":
            x = block.requested_epochs
            ax.set_xticks(x)
        else:
            x = np.arange(len(block))
            labels = block.architecture if stage == "architecture" else block.profile
            ax.set_xticks(x, labels)
        parts = ("train", "val") if stage == "duration" else ("val",)
        for part in parts:
            ax.errorbar(x, block[f"{part}_macro_f1_mean"], yerr=block[f"{part}_macro_f1_std"],
                        fmt="o-" if stage == "duration" else "o", capsize=4,
                        label="Training" if part == "train" else "Validation")
        ax.set(xlabel=xlabel, ylabel="Macro-F1 (mean ± fold SD)")
        if stage == "duration":
            ax.legend()
        ax.grid(axis="y", alpha=.2)
        save_figure(fig, out, filename)

    data = summary.loc[metadata["chart_ids"]["regularization"]]
    panels = list(data.groupby("architecture", sort=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(9, 4), layout="constrained", squeeze=False,
                             sharey=True)
    for ax, (architecture, block) in zip(axes[0], panels):
        block = block.sort_values("alpha")
        for part, label in (("train", "Training"), ("val", "Validation")):
            ax.errorbar(block.alpha, block[f"{part}_macro_f1_mean"], yerr=block[f"{part}_macro_f1_std"],
                        fmt="o-", capsize=3, label=label)
        ax.set(xscale="log", xlabel="L2 strength (alpha)", title=f"Hidden layers: {architecture}")
        ax.legend()
    axes[0, 0].set_ylabel("Macro-F1 (mean ± fold SD)")
    save_figure(fig, out, "regularization_curve")


def plot_evaluation(baseline_curves, selected_curves, matrix, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
    for ax, title, curves in zip(axes, ("Baseline", "Selected MLP"), (baseline_curves, selected_curves)):
        for fold, curve in enumerate(curves, 1):
            ax.plot(np.arange(1, len(curve) + 1), curve, label=f"Fold {fold}")
        ax.set(title=title, xlabel="Epoch", yscale="log")
    axes[0].set_ylabel("Training objective (log scale)")
    axes[1].legend()
    save_figure(fig, out, "loss_curve")

    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    counts = np.asarray(matrix)
    heatmap = ax.imshow(counts, cmap="Blues", vmin=0)
    for actual, predicted in np.ndindex(counts.shape):
        count = counts[actual, predicted]
        ax.text(predicted, actual, str(count), ha="center", va="center",
                color="white" if count > counts.max() / 2 else "#172b4d")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=20)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set(xlabel="Predicted sport", ylabel="Actual sport")
    fig.colorbar(heatmap, ax=ax, label="Development rows")
    save_figure(fig, out, "confusion_matrix")


def evaluate(out):
    metadata = json.loads((out / "best_config.json").read_text())
    settings = metadata["config"]
    config = MLPConfig(**{**settings, "hidden": tuple(settings["hidden"])})
    cv = DevelopmentCV()
    rows, curves, probabilities = cv.run(config, seed=metadata["seed"])
    _, baseline_curves, _ = cv.run(BASELINE) if config != BASELINE else (rows, curves, probabilities)
    cv_summary = summarize(rows).iloc[0].to_dict()
    report = {"config_id": config.id, "fold_summary": cv_summary,
              "oof": oof_metrics(cv.y, probabilities)}
    (out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = pd.read_csv(out / "cv_summary.csv")
    plot_comparisons(summary, pd.read_csv(out / "cv_results.csv"), metadata, out)
    plot_evaluation(baseline_curves, curves, report["oof"]["confusion_matrix"], out)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS, help="Directory created by tuning")
    with threadpool_limits(limits=1):
        evaluate(parser.parse_args().out)


if __name__ == "__main__":
    main()
