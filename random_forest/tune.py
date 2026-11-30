"""Staged random-forest tuning on grouped development CV.

python random_forest/tune.py baseline   # sklearn-default forest (README example), default encoder
python random_forest/tune.py grid       # stage 1: proposal grid, default encoder
python random_forest/tune.py extend '<json list of param dicts>'  # boundary extensions
python random_forest/tune.py profiles '<json params>'             # stage 2: encoder comparison
python random_forest/tune.py retune     # stage 2b: alternative encoders x {300,500} x {log2,sqrt}
python random_forest/tune.py seeds '<json list of [profile, params]>'  # stage 4: seeds 7, 311

All results append to results/cv_results.csv (one row per fold).
"""
import itertools
import json
import sys

from threadpoolctl import threadpool_limits

from common import PROFILES, append_results, config_id, evaluate

GRID = dict(
    n_estimators=[100, 300, 500],
    max_depth=[5, 10, 20, 30, None],
    min_samples_leaf=[1, 2, 5, 10],
    max_features=["sqrt", "log2", 0.2],
)


def run(params, profile="default", seed=42, stage=""):
    rows = evaluate(params, profile, seed, stage)
    append_results(rows)
    f1 = sum(r["val_f1"] for r in rows) / len(rows)
    print(f"{stage:10s} {profile:18s} s{seed:<4d} {config_id(params):28s} val_f1={f1:.4f}", flush=True)


def main():
    stage = sys.argv[1]
    with threadpool_limits(limits=1):
        if stage == "baseline":
            run(dict(n_estimators=100, max_depth=None, min_samples_leaf=1, max_features="sqrt"),
                stage="baseline")
        elif stage == "grid":
            keys = list(GRID)
            for values in itertools.product(*GRID.values()):
                run(dict(zip(keys, values)), stage="grid")
        elif stage == "extend":
            for params in json.loads(sys.argv[2]):
                run(params, stage="extend")
        elif stage == "profiles":
            params = json.loads(sys.argv[2])
            for profile in PROFILES:
                run(params, profile=profile, stage="profiles")
        elif stage == "retune":  # stage 2b: small retune of the strongest alternative encoders
            for profile in ("no_missing_flags", "counts", "raw_price"):
                for trees, feats in ((500, "log2"), (300, "sqrt"), (500, "sqrt")):
                    run(dict(n_estimators=trees, max_depth=None, min_samples_leaf=1,
                             max_features=feats), profile=profile, stage="profile_retune")
        elif stage == "seeds":
            for profile, params in json.loads(sys.argv[2]):
                for seed in (7, 311):
                    run(params, profile=profile, seed=seed, stage="seeds")
        else:
            raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    main()
