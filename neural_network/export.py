"""Refit the selected MLP on canonical development rows and export its parameters."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from platform import python_version

import numpy as np
from threadpoolctl import threadpool_limits

from data_split import development_data, separate_xy_groups
from neural_network.inference import ARTIFACT_DIR, ENCODER_FILE, FORMAT_VERSION, MODEL_FILE
from neural_network.train import MLPConfig, RESULTS, fit_mlp, parameter_count
from preprocessing import PreprocessingConfig, SurveyPreprocessor


def fit_candidate():
    selection = json.loads((RESULTS / "best_config.json").read_text())
    settings = selection["config"]
    config = MLPConfig(**{**settings, "hidden": tuple(settings["hidden"])})
    if config.id != selection["config_id"]:
        raise ValueError("Selection configuration ID does not match its settings")
    profile = selection["preprocessing"][config.profile]
    raw, y, _ = separate_xy_groups(development_data())
    encoder = SurveyPreprocessor(PreprocessingConfig(**profile)).fit(raw)
    encoded = encoder.transform(raw)
    with threadpool_limits(limits=1):
        model, _, notices = fit_mlp(encoded, y, config, seed=selection["seed"])
    for key in ("activation", "solver", "batch_size"):
        if model.get_params()[key] != selection[key]:
            raise ValueError(f"Shared trainer differs from selected {key}")
    if model.classes_.tolist() != selection["classes"] or model.n_iter_ != config.epochs:
        raise ValueError("Fitted class order or epochs differ from the selection")
    metadata = {
        "version": FORMAT_VERSION,
        "config_id": config.id,
        "training_rows": len(raw),
        "input_features": int(model.n_features_in_),
        "parameters": parameter_count(model.n_features_in_, config.hidden),
        "actual_epochs": int(model.n_iter_),
        "training_config": {
            **settings, "seed": selection["seed"], "batch_size": model.batch_size,
            "activation": model.activation, "solver": model.solver, "output": model.out_activation_,
            "early_stopping": model.early_stopping, "tol": model.tol,
            "n_iter_no_change": model.n_iter_no_change,
        },
        "preprocessing": profile,
        "classes": model.classes_.tolist(),
        "feature_names": encoder.get_feature_names_out().tolist(),
        "convergence_warnings": notices,
        "versions": {
            "python": python_version(),
            **{package: version(package) for package in ("numpy", "pandas", "scikit-learn",
                                                         "scipy", "threadpoolctl")},
        },
    }
    return raw, encoder, model, metadata


def save_candidate(directory, encoder, model, metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    encoder_path = directory / ENCODER_FILE
    encoder.save(encoder_path)
    metadata = {**metadata, "encoder_sha256": sha256(encoder_path.read_bytes()).hexdigest()}
    arrays = {f"weight_{i}": matrix for i, matrix in enumerate(model.coefs_)}
    arrays.update({f"bias_{i}": vector for i, vector in enumerate(model.intercepts_)})
    payload = json.dumps(metadata, ensure_ascii=False, allow_nan=False).encode("utf-8")
    np.savez_compressed(directory / MODEL_FILE, metadata=np.frombuffer(payload, dtype=np.uint8), **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args()
    _, encoder, model, metadata = fit_candidate()
    save_candidate(args.out, encoder, model, metadata)
    print(json.dumps({key: value for key, value in metadata.items() if key != "feature_names"}, indent=2))
    for name in (MODEL_FILE, ENCODER_FILE):
        print(f"{args.out / name}  {(args.out / name).stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
