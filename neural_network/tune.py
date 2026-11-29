"""Run the staged development search and save aggregate results."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from data_split import LABELS
from neural_network.train import BASELINE, DevelopmentCV, PROFILES, RESULTS, summarize

ARCHITECTURES = ((16,), (32,), (64,), (128,), (256,), (64, 32), (128, 64))
ALPHAS = (0.00001, 0.0001, 0.001, 0.01, 0.1)
RATES = (0.0001, 0.001, 0.01)
BUDGETS = (50, 100, 200, 300, 500)
TIE_MARGIN = 0.003
EXTRA_SEEDS = (7, 311)


def rank(summary):
    return summary.sort_values(["val_macro_f1_mean", "val_accuracy_mean", "config_id"],
                               ascending=[False, False, True])


def choose(summary):
    best = summary.val_macro_f1_mean.max()
    near = summary.loc[summary.val_macro_f1_mean >= best - TIE_MARGIN]
    return near.sort_values(
        ["parameters_mean", "val_macro_f1_std", "val_accuracy_mean", "val_macro_f1_mean", "config_id"],
        ascending=[True, True, False, False, True],
    ).iloc[0].config_id


def search(cv, out):
    configs, runs = {}, {}
    chart_ids = {}

    def run(config, stage):
        if config.id not in runs:
            configs[config.id] = config
            runs[config.id], _, _ = cv.run(config, stage=stage)
            metric = runs[config.id].val_macro_f1.mean()
            print(f"{stage:16} {config.id:45} {metric:.4f}", flush=True)
        return config.id

    def compare(stage, candidates):
        ids = list(dict.fromkeys(run(candidate, stage) for candidate in candidates))
        chart_ids[stage] = ids
        return rank(summarize(pd.concat([runs[key] for key in ids])))

    architecture = compare("architecture", (replace(BASELINE, hidden=h) for h in ARCHITECTURES))
    promising = [configs[key] for key in architecture.config_id.iloc[:2]]
    regularization = compare("regularization", (replace(c, alpha=a) for c in promising for a in ALPHAS))
    regularization_ranked = [configs[key] for key in regularization.config_id]
    per_arch = [next(c for c in regularization_ranked if c.hidden == parent.hidden)
                for parent in promising]
    rates = compare("learning_rate", (replace(c, learning_rate=r) for c in per_arch for r in RATES))
    anchor = configs[rates.iloc[0].config_id]
    duration = compare("duration", (replace(anchor, epochs=e) for e in BUDGETS))
    duration_best = configs[duration.iloc[0].config_id]
    encoding = compare("preprocessing", (replace(duration_best, profile=p) for p in PROFILES))
    best_other_encoding = configs[encoding.loc[encoding.config_id != duration_best.id].iloc[0].config_id]
    alternate = next(c for c in per_arch if c.hidden != anchor.hidden)

    compare("combined", (
        replace(alternate, epochs=duration_best.epochs, profile=best_other_encoding.profile),
        replace(anchor, learning_rate=BASELINE.learning_rate, alpha=BASELINE.alpha,
                epochs=duration_best.epochs, profile=best_other_encoding.profile),
        replace(duration_best, alpha=ALPHAS[-2] if duration_best.alpha == ALPHAS[-1] else ALPHAS[-1],
                profile=best_other_encoding.profile),
        replace(duration_best, profile=best_other_encoding.profile,
                epochs=100 if duration_best.epochs != 100 else 300),
    ))

    seed42 = summarize(pd.concat(runs.values(), ignore_index=True))
    selected = choose(seed42)
    finalists = list(dict.fromkeys([selected, *rank(seed42).config_id.iloc[:2]]))
    extra_rows = []
    for config_id in finalists:
        for seed in EXTRA_SEEDS:
            rows, _, _ = cv.run(configs[config_id], seed=seed, stage=runs[config_id].iloc[0].stage)
            extra_rows.append(rows)
            print(f"seed check       {config_id:45} seed={seed} {rows.val_macro_f1.mean():.4f}", flush=True)
    output = pd.concat([*runs.values(), *extra_rows], ignore_index=True)
    output.to_csv(out / "cv_results.csv", index=False)
    summarize(output).to_csv(out / "cv_summary.csv", index=False)

    metadata = {
        "config_id": selected,
        "config": asdict(configs[selected]),
        "preprocessing": {name: asdict(profile) for name, profile in PROFILES.items()},
        "classes": LABELS, "seed": 42, "batch_size": 64, "activation": "relu", "solver": "adam",
        "chart_ids": chart_ids, "finalists": finalists, "tie_margin": TIE_MARGIN,
    }
    (out / "best_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Selected {selected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        search(DevelopmentCV(), out)


if __name__ == "__main__":
    main()
