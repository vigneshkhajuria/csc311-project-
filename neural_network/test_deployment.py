"""Verify the deployed candidate against sklearn and the course entry point."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data_split import LABELS
from neural_network.export import fit_candidate, save_candidate
from neural_network.inference import ARTIFACT_DIR, ENCODER_FILE, MODEL_FILE, NumpyMLP
from neural_network.pred_mlp import predict_all
from neural_network.stage_submission import MAX_SUBMISSION_BYTES, stage_submission
from preprocessing import FEATURE_COLUMNS

PROBE = """
import json
from pathlib import Path
import sys
from time import perf_counter

class BlockTraining:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "sklearn", "scipy", "torch", "tensorflow", "joblib",
            "threadpoolctl", "neural_network", "data_split",
        }:
            raise AssertionError("Unexpected inference import: " + fullname)

def block_network(event, args):
    if event.startswith("socket."):
        raise AssertionError("Network use: " + event)

sys.meta_path.insert(0, BlockTraining())
sys.addaudithook(block_network)
sys.path.insert(0, sys.argv[1])
from pred import predict_all
start = perf_counter()
predictions = predict_all(sys.argv[2])
print(json.dumps({"predictions": predictions, "seconds": perf_counter() - start}))
assert Path("data").exists() is False
"""


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.encoder, cls.reference, cls.metadata = fit_candidate()
        cls.model = NumpyMLP.load()
        columns = list(FEATURE_COLUMNS.values())
        unseen = {column: "" for column in columns}
        unseen[FEATURE_COLUMNS["food"]] = "zxqneverobserved"
        unseen[FEATURE_COLUMNS["venue"]] = "unseenzxqvenue"
        cls.synthetic = pd.DataFrame([unseen, {column: "" for column in columns}])
        cls.batch = pd.concat([cls.raw.iloc[57::-1], cls.synthetic], ignore_index=True)

    def test_selection_and_export_contents(self):
        model = self.model
        self.assertEqual(tuple(model.classes_), LABELS)
        self.assertEqual(model.metadata["training_rows"], 696)
        self.assertEqual(model.metadata["actual_epochs"], 300)
        self.assertEqual(model.encoder.config.text_weight, "tfidf")
        self.assertEqual(model.n_features_in_, self.reference.n_features_in_)
        self.assertEqual(model.metadata["input_features"], model.n_features_in_)
        self.assertEqual(model.metadata["parameters"], sum(p.size for p in (*model.weights, *model.biases)))
        np.testing.assert_array_equal(model.feature_names_, self.encoder.get_feature_names_out())
        for exported, learned in zip((*model.weights, *model.biases),
                                     (*self.reference.coefs_, *self.reference.intercepts_)):
            np.testing.assert_allclose(exported, learned, rtol=1e-12, atol=1e-12)

    def test_probability_and_prediction_parity(self):
        raw = pd.concat([self.raw, self.synthetic], ignore_index=True)
        features = self.encoder.transform(raw)
        np.testing.assert_array_equal(features, self.model.encoder.transform(raw))
        with threadpool_limits(limits=1):
            expected = self.reference.predict_proba(features)
            actual = self.model.predict_proba_encoded(features)
            np.testing.assert_array_equal(self.model.predict(raw), self.reference.predict(features))
            np.testing.assert_array_equal(self.model.predict_proba(raw), actual)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-12)
        difference = float(np.max(np.abs(actual - expected)))
        print(f"Parity on {len(raw)} rows: max absolute probability difference {difference:.3g}, "
              "class agreement 100%", flush=True)

    def test_empty_input_and_wrong_encoded_shape(self):
        self.assertEqual(self.model.predict_proba(self.raw.iloc[:0]).shape, (0, 3))
        self.assertEqual(self.model.predict(self.raw.iloc[:0]).tolist(), [])
        with self.assertRaises(ValueError):
            self.model.predict_encoded(np.empty((3, self.model.n_features_in_ + 1)))

    def test_serialization_round_trip_and_encoder_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save_candidate(path, self.encoder, self.reference, self.metadata)
            restored = NumpyMLP.load(path)
            np.testing.assert_array_equal(restored.encoder.transform(self.batch), self.encoder.transform(self.batch))
            np.testing.assert_array_equal(restored.predict(self.batch), self.model.predict(self.batch))
            with (path / ENCODER_FILE).open("ab") as file:
                file.write(b"changed")
            with self.assertRaisesRegex(ValueError, "does not match"):
                NumpyMLP.load(path)

    def test_repo_entrypoint_preserves_row_order(self):
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder) / "input.csv"
            self.batch.assign(extra="extra").to_csv(csv, index=False)
            expected = self.reference.predict(self.encoder.transform(self.batch)).tolist()
            self.assertGreater(len(set(expected)), 1)
            self.assertEqual(predict_all(csv), expected)
            self.batch.iloc[:0].to_csv(csv, index=False)
            self.assertEqual(predict_all(csv), [])

    def test_standalone_submission_size_imports_runtime_and_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            stage = path / "submission"
            cwd = path / "different-cwd"
            cwd.mkdir()
            size = stage_submission(stage)
            files = {str(file.relative_to(stage)) for file in stage.rglob("*") if file.is_file()}
            self.assertEqual(files, {"pred.py", "inference.py", "preprocessing.py",
                                     f"artifacts/{MODEL_FILE}", f"artifacts/{ENCODER_FILE}"})
            self.assertEqual(size, sum((stage / name).stat().st_size for name in files))
            self.assertLess(size, MAX_SUBMISSION_BYTES)
            csv = path / "synthetic-and-development.csv"
            self.batch.assign(label="ignored", extra="ignored").to_csv(csv, index=False)
            start = perf_counter()
            result = subprocess.run([sys.executable, "-IB", "-c", PROBE, str(stage), str(csv)],
                                    cwd=cwd, capture_output=True, text=True, check=True, timeout=60)
            cold_seconds = perf_counter() - start
            metrics = json.loads(result.stdout)
            expected = self.reference.predict(self.encoder.transform(self.batch)).tolist()
            self.assertEqual(metrics["predictions"], expected)
            self.assertEqual(len(expected), 60)
            self.assertLess(cold_seconds, 60)
            print(f"Staged package: {size:,} bytes, 60 predictions in {cold_seconds:.4f} s "
                  f"cold process ({metrics['seconds']:.4f} s in predict_all)", flush=True)
            for name in (MODEL_FILE, ENCODER_FILE):
                print(f"{name}: {(ARTIFACT_DIR / name).stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    unittest.main()
