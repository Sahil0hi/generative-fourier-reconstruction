"""Shared OrganAMNIST data and real-image Fourier operators for Stage 4."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch


STAGE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = STAGE_DIR.parent / "stage_3" / "data" / "organamnist.npz"
SPATIAL_AXES = (-2, -1)


def load_data(path):
    """Read the official 28-by-28 uint8 splits and normalize intensities to [0, 1]."""
    with np.load(path, allow_pickle=False) as archive:
        splits = {}
        for split in ("train", "val", "test"):
            images = archive[f"{split}_images"]
            if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != np.uint8:
                raise ValueError(f"Expected uint8 OrganAMNIST {split} images of shape (N, 28, 28)")
            splits[split] = images.astype(np.float32) / np.float32(255)
    return splits


def select_ids(size, count, seed=None):
    """Select the Stage 3 prefix or a seeded subset within an official split."""
    if not 1 <= count <= size:
        raise ValueError(f"Expected a subset size between 1 and {size}, got {count}")
    if seed is None:
        return np.arange(count, dtype=np.int64)
    return np.random.default_rng(seed).choice(size, count, replace=False)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_run_dir(root, name):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = Path(root) / f"{name}_{stamp}_{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def write_json(path, obj):
    """Store standard JSON, rejecting non-finite numbers instead of hiding them."""
    path = Path(path)
    payload = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def fft2c(images):
    shifted = torch.fft.ifftshift(images, dim=SPATIAL_AXES)
    transformed = torch.fft.fft2(shifted, dim=SPATIAL_AXES, norm="ortho")
    return torch.fft.fftshift(transformed, dim=SPATIAL_AXES)


def ifft2c(kspace):
    shifted = torch.fft.ifftshift(kspace, dim=SPATIAL_AXES)
    transformed = torch.fft.ifft2(shifted, dim=SPATIAL_AXES, norm="ortho")
    return torch.fft.fftshift(transformed, dim=SPATIAL_AXES)


def make_mask(lines, seed=None, size=28, center_lines=3):
    """Select Cartesian rows, with Stage 3's evenly spaced mask as the default."""
    if not 1 <= lines <= size or not 0 <= center_lines <= size:
        raise ValueError("Expected a valid row count and center width")
    central_count = min(lines, center_lines)
    start = size // 2 - central_count // 2
    central = np.arange(start, start + central_count)
    outside = np.setdiff1d(np.arange(size), central)
    extra_count = lines - central_count
    if extra_count == 0:
        sampled = central
    elif seed is None:
        step = len(outside) / extra_count
        sampled = np.concatenate([central, outside[(np.arange(extra_count) * step).astype(int)]])
    else:
        sampled = np.concatenate([central, np.random.default_rng(seed).choice(
            outside, extra_count, replace=False
        )])
    mask = torch.zeros((size, size), dtype=torch.bool)
    mask[sampled, :] = True
    return mask


def measure(images, mask, noise_std=0.0, seed=0):
    """Return a complex grid with zeros off-mask and iid noise per real/imaginary coordinate."""
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Noise standard deviation must be finite and nonnegative")
    mask = mask.to(device=images.device)
    spectrum = fft2c(images)
    if noise_std:
        generator = torch.Generator(device=images.device).manual_seed(seed)
        noise = torch.randn((*spectrum.shape, 2), device=images.device,
                            dtype=spectrum.real.dtype, generator=generator)
        spectrum = spectrum + noise_std * torch.view_as_complex(noise)
    return spectrum * mask


def measurement_score(images, measurements, mask, effective_variance):
    """Real-coordinate gradient of the surrogate Gaussian log likelihood."""
    residual = (measurements - fft2c(images)) * mask.to(device=images.device)
    return ifft2c(residual).real / effective_variance
