"""Evaluate Stage 4 on validation cases, then score a chosen protocol on test cases."""

import argparse
import csv
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA

from common import DEFAULT_DATA, STAGE_DIR, create_run_dir, fft2c, file_sha256, load_data
from common import make_mask, measure, select_ids, write_json
from reconstruct import ReconstructionSettings, build_reconstructor, fit_vae


COMPARISON = ("zero_fill", "conjugate_fill", "pca", "vae", "score")
METRICS = ("mse", "psnr", "mmd2", "measurement_mse", "seconds")
FEATURE_RANK = 32
MMD_REFERENCE_SEED = 426


def validate_checkpoint_hashes(entry, score_path, vae_path):
    """Allow checkpoint relocation while retaining the locked weights."""
    if file_sha256(score_path) != entry["score_sha256"]:
        raise ValueError(f"Score checkpoint differs from the validation lock: {score_path}")
    if file_sha256(vae_path) != entry["vae_sha256"]:
        raise ValueError(f"VAE checkpoint differs from the validation lock: {vae_path}")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def squared_distances(x, y):
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    distances = (x ** 2).sum(1)[:, None] + (y ** 2).sum(1) - 2 * (x @ y.T)
    return np.maximum(distances, 0)


def median_bandwidth(features):
    distances = squared_distances(features, features)
    off_diagonal = distances[np.triu_indices(len(features), k=1)]
    positive_distances = off_diagonal[off_diagonal > 0]
    if len(positive_distances) == 0:
        raise ValueError("Validation features are identical. MMD bandwidth is undefined.")
    return float(np.sqrt(np.median(positive_distances)))


def mmd2(predictions, references, bandwidth):
    """Biased squared RBF MMD, with equal numbers of independent image cases."""
    scale = 2 * bandwidth ** 2
    within_predictions = np.exp(-squared_distances(predictions, predictions) / scale)
    within_references = np.exp(-squared_distances(references, references) / scale)
    between = np.exp(-squared_distances(predictions, references) / scale)
    return float(max(0.0, within_predictions.mean() + within_references.mean() - 2 * between.mean()))


def unique_paths(paths, expected):
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} checkpoint paths in seed order.")
    return [Path(path).resolve() for path in paths]


def score_metadata(path, digest, train_size, val_size):
    info = torch.load(path, map_location="cpu", weights_only=True)
    if info.get("format") != "organamnist_score_v1":
        raise ValueError(f"Unrecognized score checkpoint: {path}")
    if info["data_sha256"] != digest:
        raise ValueError(f"Score checkpoint used a different archive: {path}")
    train_ids = np.asarray(info["train_ids"])
    val_ids = np.asarray(info["val_ids"])
    for ids, size in ((train_ids, train_size), (val_ids, val_size)):
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) == 0
                or ids.min() < 0 or ids.max() >= size or len(np.unique(ids)) != len(ids)):
            raise ValueError(f"Invalid split IDs in {path}.")
    recipe = {key: info["settings"][key]
              for key in ("epochs", "batch_size", "learning_rate", "precision")}
    return int(info["seed"]), train_ids, val_ids, info["sigmas"], info["model_config"], recipe


def cohorts(path, split, count):
    """Preserve the Stage 3 prefix and match its class counts on disjoint MMD references."""
    with np.load(path, allow_pickle=False) as archive:
        labels = archive[f"{split}_labels"].reshape(-1)
    if not 2 <= count <= len(labels) // 2:
        raise ValueError(f"Case count must be between 2 and {len(labels) // 2} for MMD.")
    case_ids = select_ids(len(labels), count)
    classes, counts = np.unique(labels[case_ids], return_counts=True)
    rng = np.random.default_rng(MMD_REFERENCE_SEED)
    reference_ids = []
    for label, needed in zip(classes, counts):
        pool = np.flatnonzero(labels[count:] == label) + count
        if len(pool) < needed:
            raise ValueError(f"Class {label} has {len(pool)} disjoint {split} reference cases, "
                             f"but the requested cohort needs {needed}. Reduce the case count.")
        reference_ids.append(rng.choice(pool, size=needed, replace=False))
    return case_ids, np.sort(np.concatenate(reference_ids))


def project_features(images, mean, components):
    return (images.reshape(len(images), -1) - mean) @ components.T


def plot_case_grid(path, ids, reference, mask, results):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    indices = np.unique(np.linspace(0, len(ids) - 1, min(4, len(ids)), dtype=int))
    columns = 2 + len(COMPARISON)
    figure = Figure(figsize=(2.0 * columns, 3.3 * len(indices)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2 * len(indices), columns, squeeze=False)
    for i, index in enumerate(indices):
        image_row, error_row = axes[2 * i], axes[2 * i + 1]
        image_row[0].imshow(reference[index], cmap="gray", vmin=0, vmax=1)
        image_row[0].set_title(f"Reference {ids[index]}")
        image_row[1].imshow(mask.numpy(), cmap="gray", vmin=0, vmax=1)
        image_row[1].set_title(f"Mask ({mask.sum().item()})")
        for j, method in enumerate(COMPARISON, start=2):
            reconstructed = results[method].images[index]
            image_row[j].imshow(reconstructed, cmap="gray", vmin=0, vmax=1)
            image_row[j].set_title(method.replace("_", " "))
            error_row[j].imshow(np.abs(reconstructed - reference[index]),
                                cmap="magma", vmin=0, vmax=1)
        error_row[0].set_title("Absolute error")
        for axis in (*image_row, *error_row):
            axis.axis("off")
    figure.savefig(path, dpi=130)


def record_metrics(results, reference, mmd_reference_features, observed, mask,
                   feature_mean, feature_components, bandwidth, case_ids, seed):
    per_case = []
    per_method = []
    for method, result in results.items():
        images = result.images
        mse = np.mean((images - reference) ** 2, axis=(1, 2), dtype=np.float64)
        psnr = -10 * np.log10(np.maximum(mse, 1e-12))
        residual = fft2c(torch.from_numpy(images))[:, mask] - observed[:, mask]
        measurement_mse = residual.abs().square().mean(dim=1).numpy()
        projected = project_features(images, feature_mean, feature_components)
        mmd = mmd2(projected, mmd_reference_features, bandwidth)
        per_case.extend({"seed": seed, "method": method, "case_id": int(case_id),
                         "mse": err, "psnr": db, "measurement_mse": residual_error}
                        for case_id, err, db, residual_error
                        in zip(case_ids, mse, psnr, measurement_mse))
        per_method.append({"seed": seed, "method": method, "cases": len(reference),
                           "chains_per_case": 0 if result.samples is None else result.samples.shape[1],
                           "mse": float(mse.mean()), "psnr": float(psnr.mean()), "mmd2": mmd,
                           "measurement_mse": float(measurement_mse.mean()),
                           "seconds": result.seconds})
    return per_case, per_method


def aggregate(rows):
    summary = []
    for method in (*COMPARISON, "score_no_conditioning"):
        seed_results = [row for row in rows if row["method"] == method]
        row = {"method": method, "seeds": len(seed_results),
               "cases_per_seed": seed_results[0]["cases"],
               "chains_per_case": seed_results[0]["chains_per_case"]}
        for metric in METRICS:
            values = np.array([case[metric] for case in seed_results])
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
        summary.append(row)
    return summary


def run_evaluation(args):
    run_start = perf_counter()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    data = load_data(args.data)
    digest = file_sha256(args.data)
    split = "val" if args.command == "validate" else "test"
    if args.command == "validate":
        settings = ReconstructionSettings(pca_rank=args.pca_rank, pca_ridge=args.pca_ridge,
                                          chains=args.chains, steps_per_level=args.steps_per_level,
                                          step_ratio=args.step_ratio, gamma_scale=args.gamma_scale,
                                          variance_floor=args.variance_floor, batch_size=args.batch_size,
                                          vae_steps=args.vae_steps, vae_restarts=args.vae_restarts,
                                          vae_lr=args.vae_lr)
        measurement = {"lines": args.lines, "mask_seed": args.mask_seed, "noise_std": args.noise_std}
        score_paths = [path.resolve() for path in args.score_checkpoints]
        vae_paths = unique_paths(args.vae_checkpoints, len(score_paths)) if args.vae_checkpoints else None
        case_ids, mmd_reference_ids = cohorts(args.data, split, args.case_count)
    else:
        lock = json.loads(args.lock.read_text(encoding="utf-8"))
        if lock.get("format") != "organamnist_stage4_evaluation_v1" or lock["data_sha256"] != digest:
            raise ValueError("Select a Stage 4 validation lock for the selected dataset archive.")
        settings = ReconstructionSettings(**lock["settings"])
        measurement = lock["measurement"]
        entries = lock["checkpoints"]
        score_paths = unique_paths(args.score_checkpoints or [entry["score_path"] for entry in entries],
                                   len(entries))
        vae_paths = unique_paths(args.vae_checkpoints or [entry["vae_path"] for entry in entries],
                                 len(entries))
        for entry, score_path, vae_path in zip(entries, score_paths, vae_paths):
            validate_checkpoint_hashes(entry, score_path, vae_path)
        planned_count = lock["test_case_count"]
        if args.case_count is not None and args.case_count != planned_count:
            raise ValueError("Test case count is set in the validation lock.")
        case_ids, mmd_reference_ids = cohorts(args.data, split, planned_count)

    mask = make_mask(measurement["lines"], measurement["mask_seed"])
    if not np.isfinite(measurement["noise_std"]) or measurement["noise_std"] < 0:
        raise ValueError("Noise SD must be finite and nonnegative.")
    metadata = [score_metadata(path, digest, len(data["train"]), len(data["val"]))
                for path in score_paths]
    seeds = [entry[0] for entry in metadata]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Supply one score checkpoint per distinct model seed.")
    if args.command == "test" and (len(seeds) < 3 or seeds != [entry["seed"] for entry in entries]):
        raise ValueError("Final evaluation uses three or more matched seeds in locked order.")
    train_ids, val_ids, sigmas, model_config, recipe = metadata[0][1:]
    for _, other_train, other_val, other_sigmas, other_config, other_recipe in metadata[1:]:
        if (not np.array_equal(train_ids, other_train) or not np.array_equal(val_ids, other_val)
                or sigmas != other_sigmas or model_config != other_config or recipe != other_recipe):
            raise ValueError("Score seeds must share split IDs, architecture, noise levels and training settings.")

    if args.command == "validate":
        if not 2 <= args.test_case_count <= len(data["test"]) // 2:
            raise ValueError("Test case count must reserve a disjoint MMD reference cohort.")
        bandwidth_ids = val_ids
        feature_map = PCA(n_components=min(FEATURE_RANK, len(train_ids)), svd_solver="randomized",
                          random_state=0)
        feature_map.fit(data["train"][train_ids].reshape(len(train_ids), -1))
        feature_mean, feature_components = feature_map.mean_, feature_map.components_
        bandwidth = median_bandwidth(project_features(data["val"][bandwidth_ids], feature_mean,
                                                       feature_components))
    else:
        feature_file = args.lock.parent / lock["mmd_feature_file"]
        if file_sha256(feature_file) != lock["mmd_feature_sha256"]:
            raise ValueError("The MMD feature artifact differs from the validation lock.")
        with np.load(feature_file, allow_pickle=False) as bundle:
            feature_mean = bundle["mean"]
            feature_components = bundle["components"]
        bandwidth = lock["mmd_bandwidth"]

    run = create_run_dir(args.output_root, args.command)
    print(f"Outputs: {run}", flush=True)
    write_json(run / "settings.json", {
        "split": split, "data_sha256": digest,
        "dataset": "OrganAMNIST official CT-derived splits",
        "subject_ids_available_in_archive": False, "data_range": 1.0,
        "settings": asdict(settings), "measurement": measurement,
        "measured_complex_coefficients": mask.sum().item(),
        "sampled_fraction": mask.float().mean().item(),
        "mask_rows": mask.any(dim=1).nonzero(as_tuple=True)[0].tolist(),
        "seeds": seeds, "fft": "centered orthonormal 2D",
        "score_training": recipe, "score_model": model_config, "score_sigmas": sigmas,
        "measurement_noise": "independent real/imaginary coordinates; noise_std per coordinate",
        "point_estimator": "score mean of clipped final draws; raw real PCA and Fourier baselines",
        "mmd_bandwidth": bandwidth, "mmd": "biased squared RBF MMD on unwhitened training PCA",
        "mmd_reference": "equal-count disjoint cases, matched by class within the evaluation split",
        "mmd_reference_seed": MMD_REFERENCE_SEED,
        "device": str(device), "hardware": platform.platform(), "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "score_checkpoints": [str(path) for path in score_paths],
        "source_validation_lock": str(args.lock.resolve()) if args.command == "test" else None,
    })
    if args.command == "validate":
        np.savez(run / "mmd_features.npz", mean=feature_mean, components=feature_components,
                 bandwidth_val_ids=bandwidth_ids)
    np.savez(run / "split_ids.npz", train=train_ids, case_ids=case_ids,
             mmd_reference_ids=mmd_reference_ids)
    reference = data[split][case_ids]
    mmd_ref = project_features(data[split][mmd_reference_ids], feature_mean, feature_components)
    np.savez_compressed(run / "references.npz", images=reference,
                        mmd_images=data[split][mmd_reference_ids], mask=mask.numpy())

    records = []
    checkpoints = []
    for index, (seed, score_path) in enumerate(zip(seeds, score_paths)):
        print(f"Evaluating seed {seed} on {split} ({len(case_ids)} cases)", flush=True)
        if vae_paths is None:
            vae_path = run / f"vae_seed{seed}.pt"
            training = fit_vae(data["train"][train_ids], data["val"][val_ids], seed, device,
                               vae_path, train_ids, digest)
            write_csv(run / f"vae_training_seed{seed}.csv", training)
        else:
            vae_path = vae_paths[index]

        checkpoint_entry = {
            "seed": seed, "score_path": str(score_path), "score_sha256": file_sha256(score_path),
            "vae_path": str(vae_path.resolve()), "vae_sha256": file_sha256(vae_path),
        }
        checkpoints.append(checkpoint_entry)
        reconstructor = build_reconstructor(args.data, score_path, vae_path, mask, device, settings,
                                            data=data, data_sha256=digest)
        observed = measure(torch.from_numpy(reference), mask, measurement["noise_std"], seed + 2)
        results = reconstructor.reconstruct(observed, seed + 1, measurement["noise_std"],
                                            ablation=True, methods=COMPARISON)
        per_case, per_method = record_metrics(results, reference, mmd_ref, observed, mask,
                                              feature_mean, feature_components, bandwidth,
                                              case_ids, seed)
        records.extend(per_method)
        write_csv(run / f"per_case_seed{seed}.csv", per_case)
        write_csv(run / f"metrics_seed{seed}.csv", per_method)
        write_json(run / f"diagnostics_seed{seed}.json",
                   {method: result.diagnostics for method, result in results.items()
                    if result.diagnostics is not None})
        arrays = {method: result.images for method, result in results.items()}
        arrays.update({f"{method}_draws": result.samples for method, result in results.items()
                       if result.samples is not None})
        np.savez_compressed(run / f"reconstructions_seed{seed}.npz", measurements=observed.numpy(),
                            **arrays)
        plot_case_grid(run / f"comparison_seed{seed}.png", case_ids, reference, mask, results)
        if args.command == "validate" and args.full_mask_pilot:
            pilot_mask = make_mask(28)
            pilot = build_reconstructor(args.data, score_path, vae_path, pilot_mask, device, settings,
                                        data=data, data_sha256=digest)
            pilot_reference = reference[:settings.batch_size]
            pilot_y = measure(torch.from_numpy(pilot_reference), pilot_mask, measurement["noise_std"],
                              seed + 2)
            result = pilot.reconstruct(pilot_y, seed + 1, measurement["noise_std"],
                                       methods=("score",))["score"]
            write_json(run / f"full_mask_pilot_seed{seed}.json", {
                "cases": len(pilot_reference), "case_ids": case_ids[:len(pilot_reference)].tolist(),
                "seconds": result.seconds,
                "mse": float(np.mean((result.images - pilot_reference) ** 2)),
                "diagnostics": result.diagnostics,
            })
            np.savez_compressed(run / f"full_mask_pilot_seed{seed}.npz", reconstructions=result.images,
                                draws=result.samples, measurements=pilot_y.numpy())

    write_csv(run / "per_seed.csv", records)
    summary = aggregate(records)
    write_csv(run / "summary.csv", summary)
    method_mse = {row["method"]: row["mse_mean"] for row in summary}
    write_json(run / "outcome.json", {
        "mean_seed_mse": method_mse, "coefficients": mask.sum().item(),
        "score_mse_lower_than_vae_and_zero_filling": (
            method_mse["score"] < min(method_mse["vae"], method_mse["zero_fill"])),
        "headline_condition": measurement["lines"] == 7 and measurement["noise_std"] == 0.0
                              and measurement["mask_seed"] is None,
    })
    if args.command == "validate" and len(seeds) >= 3:
        write_json(run / "evaluation_lock.json", {
            "format": "organamnist_stage4_evaluation_v1", "data_sha256": digest,
            "settings": asdict(settings), "measurement": measurement, "checkpoints": checkpoints,
            "validation_case_ids": case_ids.tolist(), "test_case_count": args.test_case_count,
            "mmd_bandwidth": bandwidth, "mmd_feature_file": "mmd_features.npz",
            "mmd_feature_sha256": file_sha256(run / "mmd_features.npz"),
        })
    write_json(run / "timing.json", {
        "total_seconds": perf_counter() - run_start,
        "score_seconds_by_seed": {row["seed"]: row["seconds"] for row in records
                                  if row["method"] == "score"},
        "included_ablation": True,
    })


def parse_args():
    default = ReconstructionSettings()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "test"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, default=DEFAULT_DATA)
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        command.add_argument("--cpu-threads", type=int, default=2)
        command.add_argument("--output-root", type=Path, default=STAGE_DIR / "runs")
        command.add_argument("--score-checkpoints", nargs="+", type=Path, required=name == "validate")
        command.add_argument("--vae-checkpoints", nargs="+", type=Path)
        command.add_argument("--case-count", type=int, default=200 if name == "validate" else None)
    validation = commands.choices["validate"]
    validation.add_argument("--test-case-count", type=int, default=200)
    validation.add_argument("--lines", type=int, default=7)
    validation.add_argument("--mask-seed", type=int)
    validation.add_argument("--noise-std", type=float, default=0.0)
    validation.add_argument("--chains", type=int, default=default.chains)
    validation.add_argument("--steps-per-level", type=int, default=default.steps_per_level)
    validation.add_argument("--step-ratio", type=float, default=default.step_ratio)
    validation.add_argument("--gamma-scale", type=float, default=default.gamma_scale)
    validation.add_argument("--variance-floor", type=float, default=default.variance_floor)
    validation.add_argument("--batch-size", type=int, default=default.batch_size)
    validation.add_argument("--pca-rank", type=int, default=default.pca_rank)
    validation.add_argument("--pca-ridge", type=float, default=default.pca_ridge)
    validation.add_argument("--vae-steps", type=int, default=default.vae_steps)
    validation.add_argument("--vae-restarts", type=int, default=default.vae_restarts)
    validation.add_argument("--vae-lr", type=float, default=default.vae_lr)
    validation.add_argument("--full-mask-pilot", action="store_true")
    commands.choices["test"].add_argument("--lock", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
