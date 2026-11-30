"""Train the selected random forest and export it for NumPy-only prediction.

Usage (from the repository root):

    python random_forest/train.py                 # fit on the 696 development rows (the evaluated model)
    python random_forest/train.py --scope all     # fit on all 870 labelled rows (optional final refit)
    python random_forest/train.py --stage /tmp/rf_submission   # also copy a ready-to-submit folder

Outputs in random_forest/artifacts/:
    rf_preprocessing.npz  fitted SurveyPreprocessor (SurveyPreprocessor.save format, no pickle)
    rf_model.npz          all trees flattened into global node arrays (see pred.py for the layout)
    rf_metadata.json      settings, data scope, sizes, parity results

The hyperparameters were chosen by grouped 5-fold CV on the development rows only
(see docs/RANDOM_FOREST_DEVELOPMENT_LOG.md); nothing here is tuned.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from data_split import LABELS, load_training_data, respondent_split, separate_xy_groups  # noqa: E402
from preprocessing import PreprocessingConfig, SurveyPreprocessor  # noqa: E402

# Frozen selection (results/best_config.json): 300 trees, unlimited depth, leaf 1, log2 features.
PARAMS = dict(n_estimators=300, max_depth=None, min_samples_leaf=1, max_features="log2",
              criterion="gini", bootstrap=True, random_state=42)
ENCODER = PreprocessingConfig()  # shared default encoder
ARTIFACTS = HERE / "artifacts"


def export_forest(model):
    """Flatten every tree into one set of arrays with *global* child indices, so prediction can
    walk all trees for all rows at once. Leaves have left == right == -1."""
    lefts, rights, feats, thresholds, values, roots = [], [], [], [], [], []
    offset = 0
    for estimator in model.estimators_:
        tree = estimator.tree_
        left, right = tree.children_left.astype(np.int64), tree.children_right.astype(np.int64)
        is_leaf = left == -1
        lefts.append(np.where(is_leaf, -1, left + offset))
        rights.append(np.where(is_leaf, -1, right + offset))
        feats.append(np.where(is_leaf, 0, tree.feature))  # leaf feature unused; keep index valid
        thresholds.append(tree.threshold)
        # sklearn >= 1.4 stores class fractions per node; normalise explicitly to be safe.
        v = tree.value[:, 0, :]
        values.append(v / v.sum(axis=1, keepdims=True))
        roots.append(offset)
        offset += tree.node_count
    return dict(
        children_left=np.concatenate(lefts).astype(np.int32),
        children_right=np.concatenate(rights).astype(np.int32),
        feature=np.concatenate(feats).astype(np.int16),
        threshold=np.concatenate(thresholds).astype(np.float64),  # keep float64: exact parity
        value=np.concatenate(values).astype(np.float64),
        roots=np.array(roots, dtype=np.int32),
        classes=np.array(LABELS),
        n_features=np.array(model.n_features_in_, dtype=np.int64),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["dev", "all"], default="dev",
                        help="dev = 696 development rows (default; the model scored on the "
                             "reserve); all = all 870 labelled rows")
    parser.add_argument("--stage", type=Path, default=None,
                        help="copy pred.py, preprocessing.py and artifacts into this NEW folder")
    args = parser.parse_args()

    frame = load_training_data()
    dev, reserved = respondent_split(frame)
    rows = dev if args.scope == "dev" else np.arange(len(frame))
    X, y, _ = separate_xy_groups(frame.iloc[rows].reset_index(drop=True))

    with threadpool_limits(limits=1):
        start = time.perf_counter()
        encoder = SurveyPreprocessor(ENCODER).fit(X)  # fitted on exactly the training rows
        features = encoder.transform(X)
        model = RandomForestClassifier(n_jobs=2, **PARAMS).fit(features, y)
        fit_seconds = time.perf_counter() - start
    assert tuple(model.classes_) == LABELS

    ARTIFACTS.mkdir(exist_ok=True)
    encoder.save(ARTIFACTS / "rf_preprocessing.npz")
    np.savez_compressed(ARTIFACTS / "rf_model.npz", **export_forest(model))

    # Parity: the NumPy predictor must reproduce sklearn on the training rows and, for the dev
    # model, on the reserved rows (labels are not used here, only predictions are compared).
    sys.path.insert(0, str(HERE))
    from pred import RandomForestNumpy, load_encoder
    numpy_model, numpy_encoder = RandomForestNumpy(ARTIFACTS / "rf_model.npz"), load_encoder(
        ARTIFACTS / "rf_preprocessing.npz")
    checks = {"train": X}
    if args.scope == "dev":
        checks["reserved"] = separate_xy_groups(frame.iloc[reserved].reset_index(drop=True))[0]
    parity = {}
    for name, data in checks.items():
        p_sk = model.predict_proba(encoder.transform(data))
        p_np = numpy_model.predict_proba(numpy_encoder.transform(data))
        parity[name] = dict(rows=len(data), max_abs_prob_diff=float(np.abs(p_sk - p_np).max()),
                            label_agreement=float((p_sk.argmax(1) == p_np.argmax(1)).mean()))
        assert parity[name]["max_abs_prob_diff"] < 1e-12 and parity[name]["label_agreement"] == 1.0

    meta = dict(scope=args.scope, n_rows=int(len(y)), params=PARAMS, encoder="PreprocessingConfig()",
                n_features=int(encoder.n_features_out_),
                n_nodes=int(sum(e.tree_.node_count for e in model.estimators_)),
                max_depth_reached=int(max(e.tree_.max_depth for e in model.estimators_)),
                fit_seconds=round(fit_seconds, 3),
                model_bytes=(ARTIFACTS / "rf_model.npz").stat().st_size,
                encoder_bytes=(ARTIFACTS / "rf_preprocessing.npz").stat().st_size, parity=parity)
    (ARTIFACTS / "rf_metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    if args.stage:
        if args.stage.exists() and any(args.stage.iterdir()):
            raise SystemExit(f"{args.stage} must be a new or empty folder")
        (args.stage / "artifacts").mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / "pred.py", args.stage / "pred.py")
        shutil.copy2(ROOT / "preprocessing.py", args.stage / "preprocessing.py")
        for name in ("rf_model.npz", "rf_preprocessing.npz"):
            shutil.copy2(ARTIFACTS / name, args.stage / "artifacts" / name)
        total = sum(p.stat().st_size for p in args.stage.rglob("*") if p.is_file())
        print(f"staged submission in {args.stage} ({total:,} bytes)")


if __name__ == "__main__":
    main()
