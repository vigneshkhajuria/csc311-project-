"""Copy only the files needed to run the MLP candidate independently."""
import argparse
from pathlib import Path
from shutil import copyfile

from neural_network.inference import ARTIFACT_DIR, ENCODER_FILE, MODEL_FILE

PACKAGE = Path(__file__).resolve().parent
MAX_SUBMISSION_BYTES = 10_000_000


def stage_submission(destination):
    destination = Path(destination)
    manifest = {
        "pred.py": PACKAGE / "pred_mlp.py",
        "inference.py": PACKAGE / "inference.py",
        "preprocessing.py": PACKAGE.parent / "preprocessing.py",
        **{f"artifacts/{name}": ARTIFACT_DIR / name for name in (MODEL_FILE, ENCODER_FILE)},
    }
    size = sum(source.stat().st_size for source in manifest.values())
    if size >= MAX_SUBMISSION_BYTES:
        raise ValueError(f"Submission is too large ({size:,} bytes)")
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Stage the submission in a new or empty directory")
    (destination / "artifacts").mkdir()
    for name, source in manifest.items():
        copyfile(source, destination / name)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    destination = parser.parse_args().destination
    size = stage_submission(destination)
    print(f"{destination.resolve()}  {size:,} bytes")


if __name__ == "__main__":
    main()
