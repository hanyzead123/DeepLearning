"""Verify/import transferred CIFAR archives using stdlib only; no evaluation or resplitting."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]
SPECS = {"cifar-10-python.tar.gz": "c58f30108f718f92721af3b95e74349a",
         "cifar-100-python.tar.gz": "eb9058c3a382ffc7106e4002c42a8d85"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Extract locally verified archives into data/raw")
    args = parser.parse_args()
    root = ROOT / "data/raw"
    for name, expected in SPECS.items():
        path = root / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != expected:
                raise ValueError(f"Archive checksum failed: {path}")
        if args.extract:
            # Extraction only; official test files inside the archive are never unpickled/evaluated.
            with tarfile.open(path, "r:gz") as archive:
                archive.extractall(root, filter="data")
    manifest = json.loads((ROOT / "deployment/stage4/RAW_TRAIN_MANIFEST.json").read_text())
    for row in manifest["files"]:
        with (ROOT / row["path"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Raw training file mismatch: {row['path']}")
    print("Both archives and all raw training/metadata hashes verified. No evaluation or manifest regeneration.")

if __name__ == "__main__":
    main()
