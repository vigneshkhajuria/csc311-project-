"""Load and apply the exported survey MLP with NumPy and pandas."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from preprocessing import SurveyPreprocessor

MODEL_FILE = "mlp_model.npz"
ENCODER_FILE = "mlp_preprocessing.npz"
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
FORMAT_VERSION = 1


class NumpyMLP:
    """A fitted encoder and its corresponding affine/ReLU/softmax network."""

    def __init__(self, encoder, weights, biases, metadata):
        self.encoder = encoder
        self.weights = tuple(weights)
        self.biases = tuple(biases)
        self.metadata = metadata
        self.classes_ = np.asarray(metadata["classes"], dtype=str)
        self.feature_names_ = np.asarray(metadata["feature_names"], dtype=str)
        self.n_features_in_ = len(self.feature_names_)
        if not np.array_equal(self.feature_names_, encoder.get_feature_names_out()):
            raise ValueError("Model feature order does not match the fitted encoder")
        if len(set(self.classes_)) != 3 or len(self.classes_) != 3:
            raise ValueError("Expected three distinct output classes")
        widths = (self.n_features_in_, *metadata["training_config"]["hidden"], len(self.classes_))
        if len(self.weights) != len(widths) - 1 or len(self.biases) != len(self.weights):
            raise ValueError("Invalid number of network layers")
        for weight, bias, inputs, outputs in zip(self.weights, self.biases, widths, widths[1:]):
            if weight.shape != (inputs, outputs) or bias.shape != (outputs,):
                raise ValueError("Invalid network layer dimensions")
            if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                raise ValueError("Network parameters must be finite")

    @classmethod
    def load(cls, directory=ARTIFACT_DIR):
        directory = Path(directory)
        encoder_path = directory / ENCODER_FILE
        with np.load(directory / MODEL_FILE, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].tobytes())
            if metadata["version"] != FORMAT_VERSION:
                raise ValueError("Unsupported MLP artifact version")
            layers = range(len(metadata["training_config"]["hidden"]) + 1)
            weights = [archive[f"weight_{i}"] for i in layers]
            biases = [archive[f"bias_{i}"] for i in layers]
        if sha256(encoder_path.read_bytes()).hexdigest() != metadata["encoder_sha256"]:
            raise ValueError("The preprocessing artifact does not match this model export")
        return cls(SurveyPreprocessor.load(encoder_path), weights, biases, metadata)

    def predict_proba_encoded(self, encoded):
        """Return probabilities in classes_ order for a two-dimensional feature matrix."""
        activations = np.asarray(encoded, dtype=np.float64)
        if activations.ndim != 2 or activations.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected a matrix with {self.n_features_in_} feature columns")
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            activations = np.maximum(activations @ weight + bias, 0.0)
        logits = activations @ self.weights[-1] + self.biases[-1]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def predict_encoded(self, encoded):
        return self.classes_[self.predict_proba_encoded(encoded).argmax(axis=1)]

    def predict_proba(self, raw):
        return self.predict_proba_encoded(self.encoder.transform(raw))

    def predict(self, raw):
        return self.predict_encoded(self.encoder.transform(raw))
