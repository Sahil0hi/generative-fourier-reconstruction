"""Train the score prior or run its required eight-image and gradient checks."""

import argparse
import csv
import math
from pathlib import Path
import platform
from time import perf_counter

import torch
from torch.nn import functional as F

from common import (
    DEFAULT_DATA,
    STAGE_DIR,
    create_run_dir,
    file_sha256,
    load_data,
    select_ids,
    write_json,
)
from score_model import ScoreNetwork


VALIDATION_NOISE_SEED = 314159


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Local OrganAMNIST 28 × 28 NPZ with official splits.",
    )
    parser.add_argument("--output-root", type=Path, default=STAGE_DIR / "runs")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--seed", type=int, default=42, help="Model and training seed.")
    parser.add_argument(
        "--data-seed", type=int,
        help="Subset seed. Omit to reuse the Stage 3 split prefixes.",
    )
    parser.add_argument("--train-count", type=int, default=2000)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--sigma-min", type=float, default=0.01)
    parser.add_argument("--sigma-max", type=float, default=0.5)
    parser.add_argument("--levels", type=int, default=10)
    parser.add_argument("--checks-only", action="store_true")
    parser.add_argument("--overfit-steps", type=int, default=2000)
    parser.add_argument("--overfit-lr", type=float, default=1e-3)
    args = parser.parse_args()

    if args.seed < 0 or (args.data_seed is not None and args.data_seed < 0):
        parser.error("Seeds must be nonnegative.")
    if args.train_count < 8 or args.val_count < 1:
        parser.error("Use at least eight training images and one validation image.")
    if min(args.epochs, args.batch_size, args.overfit_steps) < 1:
        parser.error("Epochs, batch size and overfit steps must be positive.")
    if args.checks_only and args.precision != "fp32":
        parser.error("Run diagnostics in fp32. The finite-difference check uses float64.")
    if args.width < 4 or args.width % 4:
        parser.error("Network width must be a positive multiple of four.")
    if not all(math.isfinite(value) and value > 0 for value in (
        args.learning_rate, args.overfit_lr, args.sigma_min, args.sigma_max,
    )):
        parser.error("Learning rates and noise levels must be finite and positive.")
    if args.levels < 2 or args.sigma_min >= args.sigma_max:
        parser.error("Use at least two noise levels, with sigma-min < sigma-max.")
    return args


def configure_device(name, precision):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA device for this training script.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch environment.")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("The selected CUDA device does not support bf16.")
    elif precision == "bf16":
        raise ValueError("Use fp32 for CPU training.")
    return device


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_loss_curve(path, history):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6.0, 3.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.semilogy(
        [row["step"] for row in history],
        [row["fixed_noise_mse"] for row in history],
    )
    axes.set_xlabel("Optimization step")
    axes.set_ylabel("Noise-prediction MSE")
    axes.set_title("Eight-image fit with fixed corruptions")
    axes.grid(alpha=0.25)
    figure.savefig(path, dpi=160)


def corrupt_at_levels(images, sigma, rng):
    noise = torch.randn(
        images.shape, device=images.device, dtype=images.dtype, generator=rng
    )
    return (images + sigma[:, None, None, None] * noise, sigma, noise)


def corrupt(images, sigmas, rng):
    """Draw each corruption and scale independently for denoising score matching."""
    levels = torch.randint(len(sigmas), (len(images),), device=images.device, generator=rng)
    return corrupt_at_levels(images, sigmas[levels], rng)


def noise_loss(model, corruption):
    noisy, sigma, noise = corruption
    # E||epsilon_hat - epsilon||² is the sigma²-weighted DSM objective.
    return F.mse_loss(model(noisy, sigma).float(), noise.float())


def run_training(args, model, train_images, val_images, sigmas, metadata, output_dir):
    device = train_images.device
    shuffle_rng = torch.Generator(device="cpu").manual_seed(args.seed)
    train_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    val_rng = torch.Generator(device=device).manual_seed(VALIDATION_NOISE_SEED)
    fixed_val = corrupt(val_images, sigmas, val_rng)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_val = math.inf
    best_epoch = 0
    run_start = perf_counter()
    epoch_seconds = []

    with (output_dir / "training.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_noise_mse", "val_noise_mse", "seconds"))
        for epoch in range(1, args.epochs + 1):
            sync(device)
            started = perf_counter()
            model.train()
            permutation = torch.randperm(len(train_images), generator=shuffle_rng)
            loss_sum = torch.zeros((), device=device)
            for ids in permutation.split(args.batch_size):
                batch = train_images[ids.to(device)]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=args.precision == "bf16",
                ):
                    loss = noise_loss(model, corrupt(batch, sigmas, train_rng))
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach() * len(batch)

            model.eval()
            with torch.inference_mode():
                val_sum = torch.zeros((), device=device)
                for start in range(0, len(val_images), args.batch_size):
                    end = start + args.batch_size
                    batch = tuple(tensor[start:end] for tensor in fixed_val)
                    val_sum += noise_loss(model, batch) * len(batch[0])
                val_loss = (val_sum / len(val_images)).item()

            train_loss = (loss_sum / len(train_images)).item()
            seconds = perf_counter() - started
            epoch_seconds.append(seconds)
            writer.writerow((epoch, train_loss, val_loss, seconds))
            stream.flush()
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                checkpoint = {
                    **metadata,
                    "format": "organamnist_score_v1",
                    "epoch": epoch,
                    "val_noise_mse": val_loss,
                    "model_state": {
                        key: value.detach().cpu() for key, value in model.state_dict().items()
                    },
                }
                temporary = output_dir / ".checkpoint.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output_dir / "checkpoint.pt")

            print(
                f"epoch {epoch:03d} train={train_loss:.6f} "
                f"val={val_loss:.6f} seconds={seconds:.2f}",
                flush=True,
            )

    write_json(output_dir / "summary.json", {
        "best_epoch": best_epoch,
        "best_val_noise_mse": best_val,
        "mean_epoch_seconds": sum(epoch_seconds) / len(epoch_seconds),
        "total_seconds": perf_counter() - run_start,
        "optimizer_steps": args.epochs * math.ceil(len(train_images) / args.batch_size),
    })


def finite_difference(model, fixed_corruption):
    """Check one first-layer derivative in double precision on the CPU."""
    model.eval().zero_grad(set_to_none=True)
    model = model.cpu().double()
    noisy, sigma, noise = (tensor.cpu().double() for tensor in fixed_corruption)

    def objective():
        return F.mse_loss(model(noisy, sigma), noise)

    objective().backward()
    parameter = model.input.weight.detach().view(-1)
    gradient = model.input.weight.grad.view(-1)
    index = gradient.abs().argmax().item()
    analytic = gradient[index].item()
    epsilon = 1e-5
    with torch.no_grad():
        original = parameter[index].item()
        try:
            parameter[index] = original + epsilon
            plus = objective().item()
            parameter[index] = original - epsilon
            minus = objective().item()
        finally:
            parameter[index] = original

    numerical = (plus - minus) / (2 * epsilon)
    relative_error = abs(analytic - numerical) / max(abs(analytic), abs(numerical), 1e-12)
    return {
        "parameter": "input.weight",
        "flat_parameter_index": index,
        "autodiff": analytic,
        "finite_difference": numerical,
        "epsilon": epsilon,
        "absolute_error": abs(analytic - numerical),
        "relative_error": relative_error,
        "passed": math.isclose(analytic, numerical, rel_tol=1e-4, abs_tol=1e-8),
    }


def run_checks(args, model, images, sigmas, output_dir):
    sync(images.device)
    started = perf_counter()
    rng = torch.Generator(device=images.device).manual_seed(args.seed + 2)
    indices = torch.linspace(0, len(sigmas) - 1, len(images), device=images.device)
    sigma = sigmas[indices.round().long()]
    fixed = corrupt_at_levels(images, sigma, rng)
    fresh = corrupt_at_levels(images, sigma, rng)
    with torch.no_grad():
        initial_fixed = noise_loss(model, fixed).item()
        initial_fresh = noise_loss(model, fresh).item()

    gradient_model = ScoreNetwork(args.width)
    gradient_model.load_state_dict(model.state_dict())
    gradient = finite_difference(gradient_model, fixed)
    write_json(output_dir / "gradient_check.json", gradient)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.overfit_lr)
    history = [{"step": 0, "fixed_noise_mse": initial_fixed}]
    with (output_dir / "overfit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerow(history[0])
        for step in range(1, args.overfit_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = noise_loss(model, fixed)
            loss.backward()
            optimizer.step()
            if step % 25 == 0 or step == args.overfit_steps:
                with torch.no_grad():
                    value = noise_loss(model, fixed).item()
                history.append({"step": step, "fixed_noise_mse": value})
                writer.writerow(history[-1])
                stream.flush()
                if not math.isfinite(value):
                    raise FloatingPointError(f"Non-finite eight-image loss at step {step}.")

    with torch.no_grad():
        final_fresh = noise_loss(model, fresh).item()
    final_fixed = history[-1]["fixed_noise_mse"]
    write_loss_curve(output_dir / "overfit.png", history)
    write_json(output_dir / "summary.json", {
        "initial_fixed_noise_mse": initial_fixed,
        "final_fixed_noise_mse": final_fixed,
        "fixed_noise_loss_ratio": final_fixed / initial_fixed,
        "initial_fresh_noise_mse": initial_fresh,
        "final_fresh_noise_mse": final_fresh,
        "fixed_sigmas": sigma.tolist(),
        "gradient_check_passed": gradient["passed"],
        "total_seconds": perf_counter() - started,
    })
    print(f"Eight-image fixed-noise MSE: {initial_fixed:.6g} → {final_fixed:.6g}")
    print(f"Gradient check passed: {gradient['passed']}")


def main():
    args = parse_args()
    device = configure_device(args.device, args.precision)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    data = load_data(args.data)
    train_ids = select_ids(len(data["train"]), args.train_count, args.data_seed)
    val_seed = None if args.data_seed is None else args.data_seed + 1
    val_ids = select_ids(len(data["val"]), args.val_count, val_seed)
    if args.checks_only:
        train_ids = train_ids[:8]

    train_images = torch.as_tensor(data["train"][train_ids], device=device)[:, None]
    sigmas = torch.logspace(
        math.log10(args.sigma_max),
        math.log10(args.sigma_min),
        args.levels,
        device=device,
    )
    model = ScoreNetwork(args.width).to(device)
    prefix = "score_checks" if args.checks_only else "score"
    output_dir = create_run_dir(args.output_root, f"{prefix}_seed{args.seed}")
    metadata = {
        "model_config": {"width": args.width},
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "data_path": str(args.data.resolve()),
        "data_sha256": file_sha256(args.data),
        "data_seed": args.data_seed,
        "seed": args.seed,
        "validation_noise_seed": VALIDATION_NOISE_SEED,
        "train_ids": train_ids.tolist(),
        "val_ids": [] if args.checks_only else val_ids.tolist(),
        "sigmas": sigmas.tolist(),
        "clean_image_range": [0.0, 1.0],
        "device": str(device),
        "hardware": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.machine()
        ),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "precision": args.precision,
        "settings": vars(args) | {
            "data": str(args.data),
            "output_root": str(args.output_root),
        },
    }
    write_json(output_dir / "run.json", metadata)
    print(f"Run directory: {output_dir}", flush=True)
    if args.checks_only:
        run_checks(args, model, train_images, sigmas, output_dir)
    else:
        val_images = torch.as_tensor(data["val"][val_ids], device=device)[:, None]
        run_training(args, model, train_images, val_images, sigmas, metadata, output_dir)


if __name__ == "__main__":
    main()
