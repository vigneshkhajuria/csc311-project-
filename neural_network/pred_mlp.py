"""Course CSV prediction entry point for the exported MLP candidate."""
from functools import lru_cache
import sys

import pandas as pd

if __package__:
    from .inference import NumpyMLP
else:
    from inference import NumpyMLP


@lru_cache(maxsize=1)
def _load_model():
    return NumpyMLP.load()


def predict_all(filename) -> list[str]:
    raw = pd.read_csv(filename, keep_default_na=False, dtype=str)
    return _load_model().predict(raw).tolist()


if __name__ == "__main__":
    print(predict_all(sys.argv[1]))
