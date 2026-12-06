"""Check the shared forward model and likelihood gradient on synthetic tensors."""

import argparse
import json
from pathlib import Path

import torch

from common import STAGE_DIR, create_run_dir, fft2c, ifft2c, make_mask, measure, measurement_score


def check_operators():
    size = 28
    generator = torch.Generator().manual_seed(42)
    image = torch.randn((2, size, size), dtype=torch.float64, generator=generator)
    direction = torch.randn(image.shape, dtype=image.dtype, generator=generator)
    mask = make_mask(7)

    constant = torch.ones((size, size), dtype=image.dtype)
    expected_dc = torch.zeros_like(constant, dtype=torch.complex128)
    expected_dc[size // 2, size // 2] = size
    impulse = torch.zeros_like(constant)
    impulse[size // 2 + 2, size // 2 - 3] = 1
    freq = torch.arange(-size // 2, size // 2, dtype=image.dtype)
    ky, kx = torch.meshgrid(freq, freq, indexing="ij")
    expected_phase = torch.exp(-2j * torch.pi * (2 * ky - 3 * kx) / size) / size

    y = measure(image, mask, noise_std=0.01, seed=17)
    real_dot = (fft2c(direction).conj() * y * mask).sum().real
    adjoint_dot = (direction * ifft2c(y * mask).real).sum()
    variance = 0.01**2 + 0.05**2

    def log_likelihood(candidate):
        return -((fft2c(candidate) - y) * mask).abs().square().sum() / (2 * variance)

    candidate = image + 0.1 * direction
    step = 1e-5
    finite_difference = (log_likelihood(candidate + step * direction)
                         - log_likelihood(candidate - step * direction)) / (2 * step)
    analytic = (measurement_score(candidate, y, mask, variance) * direction).sum()
    variant = image + 0.02 * direction
    paired_noise_error = ((measure(variant, mask, noise_std=0.01, seed=17) - y)
                          - measure(variant - image, mask)).abs().max()

    errors = {
        "roundtrip_max_error": (ifft2c(fft2c(image)) - image).abs().max().item(),
        "constant_dc_max_error": (fft2c(constant) - expected_dc).abs().max().item(),
        "impulse_phase_max_error": (fft2c(impulse) - expected_phase).abs().max().item(),
        "real_adjoint_abs_error": (real_dot - adjoint_dot).abs().item(),
        "paired_noise_max_error": paired_noise_error.item(),
    }
    rows = mask.any(dim=1).nonzero().flatten().tolist()
    return {
        **errors,
        "sampled_rows": rows,
        "sampled_complex_coefficients": int(mask.sum()),
        "likelihood_gradient_analytic": analytic.item(),
        "likelihood_gradient_finite_difference": finite_difference.item(),
        "passed": (rows == [0, 6, 12, 13, 14, 15, 21]
                   and max(errors.values()) < 1e-10
                   and bool(torch.isclose(analytic, finite_difference, rtol=1e-7, atol=1e-8))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=STAGE_DIR / "runs")
    args = parser.parse_args()
    output_dir = create_run_dir(args.output_root, "operator_checks")
    result = check_operators()
    payload = json.dumps(result, indent=2, allow_nan=False)
    (output_dir / "checks.json").write_text(payload + "\n", encoding="utf-8")
    print(output_dir)
    print(payload)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
