"""Native CIFAR-10 and CIFAR-100 downloader, integrity checker, and PyTorch Dataset."""

from __future__ import annotations

import hashlib
import pickle
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

CIFAR_SPECS = {
    "cifar10": {
        "url": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "filename": "cifar-10-python.tar.gz",
        "md5": "c58f30108f718f92721af3b95e74349a",
        "extracted_dir": "cifar-10-batches-py",
        "num_classes": 10,
        "train_files": [
            "data_batch_1",
            "data_batch_2",
            "data_batch_3",
            "data_batch_4",
            "data_batch_5",
        ],
        "test_files": ["test_batch"],
        "meta_file": "batches.meta",
        "label_key": b"labels",
        "class_names_key": b"label_names",
    },
    "cifar100": {
        "url": "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
        "filename": "cifar-100-python.tar.gz",
        "md5": "eb9058c3a382ffc7106e4002c42a8d85",
        "extracted_dir": "cifar-100-python",
        "num_classes": 100,
        "train_files": ["train"],
        "test_files": ["test"],
        "meta_file": "meta",
        "label_key": b"fine_labels",
        "class_names_key": b"fine_label_names",
    },
}


def normalize_dataset_name(name: str) -> str:
    """Normalize cifar-10/cifar10 and cifar-100/cifar100."""
    norm = name.strip().lower().replace("-", "").replace("_", "")
    if norm not in CIFAR_SPECS:
        raise ValueError(f"Unsupported dataset '{name}'. Expected 'cifar10' or 'cifar100'.")
    return norm


def compute_file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute MD5 checksum of a file."""
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def verify_archive_md5(archive_path: Path, expected_md5: str) -> bool:
    """Check whether an archive exists and matches expected MD5."""
    if not archive_path.exists():
        return False
    return compute_file_md5(archive_path) == expected_md5


def ensure_cifar_downloaded(dataset_name: str, data_root: str | Path = "data/raw") -> Path:
    """Download, verify MD5 integrity, and extract CIFAR-10 or CIFAR-100 if not cached."""
    key = normalize_dataset_name(dataset_name)
    spec = CIFAR_SPECS[key]
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)

    extracted_path = root / spec["extracted_dir"]
    required_files = spec["train_files"] + spec["test_files"] + [spec["meta_file"]]
    if extracted_path.exists() and all((extracted_path / fn).exists() for fn in required_files):
        return extracted_path

    archive_path = root / spec["filename"]
    if not verify_archive_md5(archive_path, spec["md5"]):
        if archive_path.exists():
            archive_path.unlink()
        print(f"Downloading {key} from {spec['url']} to {archive_path}...")
        last_exc: Exception | None = None
        for attempt in range(1, 5):
            try:
                req = urllib.request.Request(
                    spec["url"],
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp, archive_path.open("wb") as out_f:
                    while chunk := resp.read(1024 * 256):
                        out_f.write(chunk)
                actual_md5 = compute_file_md5(archive_path)
                if actual_md5 != spec["md5"]:
                    archive_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"MD5 mismatch for {archive_path}: expected {spec['md5']}, got {actual_md5}"
                    )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                archive_path.unlink(missing_ok=True)
                print(f"Download attempt {attempt}/4 failed ({exc}); retrying...")
                time.sleep(2 * attempt)
        if last_exc is not None:
            raise RuntimeError(f"Failed to download {key} after 4 attempts: {last_exc}") from last_exc

    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=root, filter="data")

    if not all((extracted_path / fn).exists() for fn in required_files):
        raise RuntimeError(f"Extraction succeeded but expected CIFAR files are missing in {extracted_path}")

    return extracted_path


def load_cifar_arrays(
    dataset_name: str,
    split: str,
    data_root: str | Path = "data/raw",
    download: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load raw HWC uint8 images, integer labels, and class names for CIFAR train or test."""
    key = normalize_dataset_name(dataset_name)
    spec = CIFAR_SPECS[key]
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got '{split}'")

    if download:
        extracted_path = ensure_cifar_downloaded(key, data_root)
    else:
        extracted_path = Path(data_root) / spec["extracted_dir"]
        if not extracted_path.exists():
            raise FileNotFoundError(f"Dataset directory not found: {extracted_path}")

    files = spec["train_files"] if split == "train" else spec["test_files"]
    data_chunks = []
    label_chunks = []
    for fn in files:
        with (extracted_path / fn).open("rb") as f:
            entry = pickle.load(f, encoding="bytes")
        data_chunks.append(entry[b"data"])
        label_chunks.extend(entry[spec["label_key"]])

    images = np.vstack(data_chunks).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    labels = np.asarray(label_chunks, dtype=np.int64)

    with (extracted_path / spec["meta_file"]).open("rb") as f:
        meta = pickle.load(f, encoding="bytes")
    class_names = [name.decode("utf-8") for name in meta[spec["class_names_key"]]]

    return images, labels, class_names


class IndexedCIFARDataset(Dataset):
    """CIFAR subset dataset returning (image, label, sample_id) or (image, label)."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        indices: list[int] | np.ndarray | None = None,
        transform: Callable | None = None,
        return_sample_id: bool = False,
        sample_id_prefix: str = "sample",
    ) -> None:
        if indices is not None:
            idx_arr = np.asarray(indices, dtype=np.int64)
            self.images = images[idx_arr]
            self.labels = labels[idx_arr]
            self.original_indices = idx_arr
        else:
            self.images = images
            self.labels = labels
            self.original_indices = np.arange(len(labels), dtype=np.int64)
        self.transform = transform
        self.return_sample_id = return_sample_id
        self.sample_id_prefix = sample_id_prefix

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        label = int(self.labels[idx])
        if self.transform is not None:
            img = self.transform(img)
        if self.return_sample_id:
            sample_id = f"{self.sample_id_prefix}_{int(self.original_indices[idx])}"
            return img, label, sample_id
        return img, label
