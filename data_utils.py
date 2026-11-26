"""Data loading, stratified splitting (seed=26005), and transformations for CIFAR-10."""

import os
import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit

ROLL_NUMBER = "M26MER005"
SEED = 26005  # All numeric characters of M26MER005 in order

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def _load_batch(filepath: Path):
    with open(filepath, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    data = batch[b"data"]  # shape (10000, 3072), uint8
    labels = np.array(batch[b"labels"], dtype=np.int64)
    images = data.reshape(-1, 3, 32, 32)  # NCHW uint8
    return images, labels


def load_cifar10_raw(data_dir: Path):
    """Load raw CIFAR-10 trainval (50k) and official test (10k) as uint8 NCHW arrays."""
    batches_dir = data_dir / "cifar-10-batches-py"
    x_list, y_list = [], []
    for i in range(1, 6):
        imgs, lbls = _load_batch(batches_dir / f"data_batch_{i}")
        x_list.append(imgs)
        y_list.append(lbls)
    x_trainval = np.concatenate(x_list, axis=0)
    y_trainval = np.concatenate(y_list, axis=0)
    x_test, y_test = _load_batch(batches_dir / "test_batch")
    return x_trainval, y_trainval, x_test, y_test


def get_stratified_split(x_trainval: np.ndarray, y_trainval: np.ndarray, seed: int = SEED):
    """Create one stratified 45,000 train / 5,000 val split using seed=26005."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=5000, random_state=seed)
    train_idx, val_idx = next(sss.split(np.zeros(len(y_trainval)), y_trainval))
    return (
        x_trainval[train_idx], y_trainval[train_idx],
        x_trainval[val_idx], y_trainval[val_idx],
        train_idx, val_idx
    )


def apply_spatial_permutation(images: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Apply a fixed 1024-pixel spatial permutation to NCHW images (preserves RGB per pixel)."""
    n, c, h, w = images.shape
    flat = images.reshape(n, c, h * w)
    permuted = flat[:, :, perm]
    return permuted.reshape(n, c, h, w)


def apply_grayscale(images: np.ndarray) -> np.ndarray:
    """Convert NCHW uint8 RGB images to 3-channel luminance grayscale float32 in [0, 1]."""
    imgs_f = images.astype(np.float32) / 255.0
    # Standard ITU-R BT.601 luminance weights
    lum = 0.299 * imgs_f[:, 0:1] + 0.587 * imgs_f[:, 1:2] + 0.114 * imgs_f[:, 2:3]
    return np.repeat(lum, 3, axis=1)


def prepare_datasets(
    data_dir: Path,
    condition: str = "clean",
    seed: int = SEED,
    noise_rate: float = 0.0,
):
    """
    Prepare (x_train, y_train, x_val, y_val, x_test, y_test, extra) as normalized float32 tensors.
    condition: 'clean', 'permuted', or 'grayscale'.
    Normalization statistics are computed strictly on the 45,000 training split.
    """
    x_tv, y_tv, x_test, y_test = load_cifar10_raw(data_dir)
    x_train, y_train, x_val, y_val, _, _ = get_stratified_split(x_tv, y_tv, seed=seed)

    if condition == "clean":
        x_tr = x_train.astype(np.float32) / 255.0
        x_va = x_val.astype(np.float32) / 255.0
        x_te = x_test.astype(np.float32) / 255.0
    elif condition == "permuted":
        rng = np.random.default_rng(seed + 101)
        perm = rng.permutation(32 * 32)
        x_tr = apply_spatial_permutation(x_train, perm).astype(np.float32) / 255.0
        x_va = apply_spatial_permutation(x_val, perm).astype(np.float32) / 255.0
        x_te = apply_spatial_permutation(x_test, perm).astype(np.float32) / 255.0
    elif condition == "grayscale":
        x_tr = apply_grayscale(x_train)
        x_va = apply_grayscale(x_val)
        x_te = apply_grayscale(x_test)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    # Channel-wise mean and std from training split only
    mean = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    std = x_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-7

    x_tr = (x_tr - mean) / std
    x_va = (x_va - mean) / std
    x_te = (x_te - mean) / std

    extra = {"mean": mean.squeeze().tolist(), "std": std.squeeze().tolist()}

    if noise_rate > 0.0:
        rng = np.random.default_rng(seed + 202)
        n_train = len(y_train)
        n_noisy = int(round(noise_rate * n_train))
        noisy_indices = rng.choice(n_train, size=n_noisy, replace=False)
        is_noisy = np.zeros(n_train, dtype=bool)
        is_noisy[noisy_indices] = True

        y_train_noisy = y_train.copy()
        for idx in noisy_indices:
            orig = y_train[idx]
            # Sample uniformly from the 9 incorrect classes
            choices = [c for c in range(10) if c != orig]
            y_train_noisy[idx] = rng.choice(choices)

        extra["y_train_clean"] = torch.from_numpy(y_train)
        extra["is_noisy"] = torch.from_numpy(is_noisy)
        y_train_out = y_train_noisy
    else:
        y_train_out = y_train

    train_ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_train_out))
    val_ds = TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_val))
    test_ds = TensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_test))
    return train_ds, val_ds, test_ds, extra


def make_loaders(train_ds, val_ds, test_ds, batch_size: int = 128, seed: int = SEED):
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    return train_loader, val_loader, test_loader
