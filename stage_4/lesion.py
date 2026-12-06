"""Paired artificial-lesion experiment on the OrganAMNIST validation or test split."""

import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from common import create_run_dir, file_sha256, load_data, make_mask, measure, write_json
from evaluate import validate_checkpoint_hashes, write_csv
from reconstruct import ReconstructionSettings, build_reconstructor


METHODS = ("zero_fill", "pca", "vae", "score")
OUTCOMES = ("preserved", "blurred_or_suppressed", "absent", "uncertain")


@dataclass(frozen=True)
class LesionProtocol:
    validation_count: int = 12
    test_count: int = 30
    case_seed: int = 840
    low_contrast: float = 0.12
    high_contrast: float = 0.24
    radius: float = 2.5
    width: float = 1.0
    foreground_min: float = 0.15
    foreground_fraction: float = 0.75
    absent_retention: float = 0.20
    preserved_retention: float = 0.70
    max_preserved_retention: float = 1.30
    max_preserved_spill: float = 0.35
    control_threshold: float = 0.08
    control_excess: float = 0.06
    borderline: float = 0.02

    def __post_init__(self):
        values = tuple(asdict(self).values())
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Protocol values must be finite")
        if not (2 <= self.validation_count and 2 <= self.test_count and 0 <= self.case_seed):
            raise ValueError("Choose at least two cases per split and a nonnegative case seed")
        if not (0 < self.low_contrast < self.high_contrast < 1):
            raise ValueError("Require 0 < low contrast < high contrast < 1")
        if not (0 < self.width <= self.radius <= 5):
            raise ValueError("Require 0 < width <= radius <= 5 pixels")
        if not (0 < self.foreground_min < 1 and 0 < self.foreground_fraction <= 1):
            raise ValueError("Foreground settings must lie between zero and one")
        if not (0 < self.absent_retention < self.preserved_retention < self.max_preserved_retention):
            raise ValueError("Use ordered retention thresholds with a positive absent threshold")
        if not (0 < self.max_preserved_spill < 1 and 0 < self.control_excess < 1):
            raise ValueError("Use a positive spill threshold and control excess below one")
        if not (0 <= self.borderline < self.control_threshold < 1):
            raise ValueError("Require a nonnegative borderline margin below the control threshold")


@dataclass(frozen=True)
class LesionSite:
    case_id: int
    row: int
    col: int


def spot_geometry(protocol):
    extent = math.ceil(protocol.radius + 2.5)
    offsets = np.arange(-extent, extent + 1)
    squared_distance = offsets[:, None] ** 2 + offsets[None, :] ** 2
    support = squared_distance <= protocol.radius**2
    ring = (squared_distance > (protocol.radius + 1) ** 2) & (
        squared_distance <= (protocol.radius + 2.5) ** 2
    )
    template = (np.exp(-squared_distance / (2 * protocol.width**2)) * support).astype(np.float32)
    return extent, support, ring, template


def patch_slices(site, extent):
    return (
        slice(site.row - extent, site.row + extent + 1),
        slice(site.col - extent, site.col + extent + 1),
    )


def select_sites(images, case_ids, count, protocol):
    """Choose inside anatomy while leaving room for the same two contrast amplitudes."""
    extent, support, _, template = spot_geometry(protocol)
    rng = np.random.default_rng(protocol.case_seed)
    centers = np.array(
        [(row, col) for row in range(extent, 28 - extent) for col in range(extent, 28 - extent)]
    )
    sites = []
    rejected_case_ids = []
    for case_id in rng.permutation(case_ids):
        image = images[case_id]
        for row, col in rng.permutation(centers):
            site = LesionSite(int(case_id), int(row), int(col))
            patch = image[patch_slices(site, extent)]
            foreground_fraction = np.mean(patch[support] >= protocol.foreground_min)
            room_to_insert = (patch + protocol.high_contrast * template).max() <= 1.0
            if foreground_fraction >= protocol.foreground_fraction and room_to_insert:
                sites.append(site)
                break
        else:
            rejected_case_ids.append(int(case_id))
        if len(sites) == count:
            return sites, rejected_case_ids
    raise ValueError(f"Found {len(sites)} eligible images among {len(case_ids)} for {count} cases")


def create_insertions(references, sites, protocol):
    extent, support, _, template = spot_geometry(protocol)
    insertions = {}
    masks = np.zeros_like(references, dtype=bool)
    for index, site in enumerate(sites):
        rows, cols = patch_slices(site, extent)
        masks[index, rows, cols] = support
    for name, amplitude in (("low", protocol.low_contrast), ("high", protocol.high_contrast)):
        inserted = references.copy()
        for index, site in enumerate(sites):
            rows, cols = patch_slices(site, extent)
            inserted[index, rows, cols] += amplitude * template
        insertions[name] = inserted
    return insertions, masks


def insertion_metrics(clean_rec, inserted_rec, inserted_ref, lesion, lesion_mask, protocol):
    change = inserted_rec - clean_rec
    retention = float(np.sum(change * lesion) / np.sum(lesion**2))
    energy = float(np.sum(change**2))
    spill = float(np.sum(change[~lesion_mask] ** 2) / energy) if energy else 0.0
    roi_mse = float(np.mean((inserted_rec[lesion_mask] - inserted_ref[lesion_mask]) ** 2))
    if retention < -protocol.absent_retention or retention > protocol.max_preserved_retention:
        outcome = "uncertain"
    elif abs(retention - protocol.absent_retention) <= protocol.borderline:
        outcome = "uncertain"
    elif retention < protocol.absent_retention:
        outcome = "absent"
    elif (retention < protocol.preserved_retention - protocol.borderline
          or spill > protocol.max_preserved_spill + protocol.borderline):
        outcome = "blurred_or_suppressed"
    elif (abs(retention - protocol.preserved_retention) <= protocol.borderline
          or abs(spill - protocol.max_preserved_spill) <= protocol.borderline):
        outcome = "uncertain"
    else:
        outcome = "preserved"
    return {
        "retention": retention,
        "spill_fraction": spill,
        "lesion_roi_mse": roi_mse,
        "outcome": outcome,
    }


def control_metrics(reference, reconstruction, site, protocol, geometry):
    extent, _, ring, template = geometry
    crop = patch_slices(site, extent)
    ref_patch, recon_patch = reference[crop], reconstruction[crop]
    norm = np.sum(template**2)
    ref_signal = float(np.sum((ref_patch - ref_patch[ring].mean()) * template) / norm)
    recon_signal = float(np.sum((recon_patch - recon_patch[ring].mean()) * template) / norm)
    excess = recon_signal - ref_signal
    if ref_signal >= protocol.control_threshold - protocol.borderline:
        outcome = "reference_feature_or_borderline"
    elif recon_signal < protocol.control_threshold - protocol.borderline or (
        excess < protocol.control_excess - protocol.borderline
    ):
        outcome = "clear"
    elif recon_signal >= protocol.control_threshold + protocol.borderline and (
        excess >= protocol.control_excess + protocol.borderline
    ):
        outcome = "invention_candidate"
    else:
        outcome = "uncertain"
    return {
        "reference_spot_amplitude": ref_signal,
        "reconstruction_spot_amplitude": recon_signal,
        "excess_spot_amplitude": excess,
        "control_outcome": outcome,
    }


def write_figure(path, protocol, site, reference, inserted, outputs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    extent, _, _, _ = spot_geometry(protocol)
    crop = patch_slices(site, extent)
    fig = Figure(figsize=(11, 12), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(6, 5)
    titles = ("Control", "Low contrast", "Low change", "High contrast", "High change")
    for axis, title in zip(axes[0], titles):
        axis.set_title(title)
    rows = [
        ("Reference", reference, inserted["low"], inserted["high"]),
        *((method, outputs["control"][method].images[0], outputs["low"][method].images[0],
           outputs["high"][method].images[0]) for method in METHODS),
        ("Score draw 1", outputs["control"]["score"].samples[0, 0],
         outputs["low"]["score"].samples[0, 0], outputs["high"]["score"].samples[0, 0]),
    ]
    for axes_row, (label, clean, low, high) in zip(axes, rows):
        for column, (axis, image) in enumerate(zip(axes_row, (clean, low, low - clean, high, high - clean))):
            limit = max(protocol.high_contrast, 0.25)
            kwargs = {"cmap": "coolwarm", "vmin": -limit, "vmax": limit} if column in (2, 4) else {
                "cmap": "gray", "vmin": 0, "vmax": 1
            }
            artist = axis.imshow(image[crop], interpolation="nearest", **kwargs)
            axis.set(xticks=[], yticks=[])
            if column == 0:
                axis.set_ylabel(label)
    fig.colorbar(artist, ax=axes[:, 4], label="Paired change", shrink=0.6, location="right")
    fig.suptitle(f"Prespecified site on case {site.case_id} (row {site.row}, column {site.col})")
    fig.savefig(path, dpi=150)


def score_conditions(seed, sites, protocol, refs, inserted, masks, measurements, outputs):
    insertion_rows = []
    control_rows = []
    geometry = spot_geometry(protocol)
    visible_fractions = {}
    for contrast, images in inserted.items():
        deltas = images - refs
        measurement_delta = (measurements[contrast] - measurements["control"]).cpu().numpy()
        visible_fractions[contrast] = np.linalg.norm(measurement_delta.reshape(len(refs), -1), axis=1) / (
            np.linalg.norm(deltas.reshape(len(refs), -1), axis=1)
        )

    for method in METHODS:
        control = outputs["control"][method]
        views = [("mean" if method == "score" else "estimate", None, control.images)]
        if control.samples is not None:
            views.extend(("individual_draw", i, control.samples[:, i]) for i in range(control.samples.shape[1]))
        for view, draw, clean_images in views:
            for index, site in enumerate(sites):
                metadata = {
                    "seed": seed,
                    "method": method,
                    "view": view,
                    "draw": draw,
                    **asdict(site),
                }
                clean = clean_images[index]
                control_rows.append({
                    **metadata,
                    **control_metrics(refs[index], clean, site, protocol, geometry),
                })
                for contrast, images in inserted.items():
                    result = outputs[contrast][method]
                    inserted_rec = result.images[index] if draw is None else result.samples[index, draw]
                    lesion = images[index] - refs[index]
                    insertion_rows.append({
                        **metadata,
                        "contrast": contrast,
                        "actual_peak_contrast": float(lesion.max()),
                        "measured_lesion_norm_fraction": float(visible_fractions[contrast][index]),
                        **insertion_metrics(clean, inserted_rec, images[index], lesion, masks[index], protocol),
                    })
    return insertion_rows, control_rows


def summaries(rows, control_rows):
    lesion_summary = []
    control_summary = []
    lesion_groups = {}
    control_groups = {}
    for row in rows:
        key = (row["seed"], row["method"], row["view"], row["contrast"])
        lesion_groups.setdefault(key, []).append(row)
    for row in control_rows:
        key = (row["seed"], row["method"], row["view"])
        control_groups.setdefault(key, []).append(row)

    for (seed, method, view, contrast), group in lesion_groups.items():
        n = len(group)
        counts = {outcome: sum(row["outcome"] == outcome for row in group) for outcome in OUTCOMES}
        lesion_summary.append({
            "seed": seed,
            "method": method,
            "view": view,
            "contrast": contrast,
            "case_count": len({row["case_id"] for row in group}),
            "observation_count": n,
            **counts,
            "preservation_rate": counts["preserved"] / n,
            "mean_retention": float(np.mean([row["retention"] for row in group])),
            "mean_spill_fraction": float(np.mean([row["spill_fraction"] for row in group])),
            "mean_lesion_roi_mse": float(np.mean([row["lesion_roi_mse"] for row in group])),
            "mean_measured_lesion_norm_fraction": float(np.mean([row["measured_lesion_norm_fraction"] for row in group])),
        })
    for (seed, method, view), group in control_groups.items():
        outcomes = [row["control_outcome"] for row in group]
        candidate = outcomes.count("invention_candidate")
        uncertain = outcomes.count("uncertain")
        excluded = outcomes.count("reference_feature_or_borderline")
        eligible = len(group) - excluded
        control_summary.append({
            "seed": seed,
            "method": method,
            "view": view,
            "case_count": len({row["case_id"] for row in group}),
            "observation_count": len(group),
            "eligible_controls": eligible,
            "reference_feature_or_borderline": excluded,
            "uncertain_controls": uncertain,
            "invention_candidates": candidate,
            "candidate_rate": candidate / eligible if eligible else None,
        })
    return lesion_summary, control_summary


def lock_validated_protocol(validation_run, output_path):
    """Call after the team reviews the completed validation artifacts."""
    manifest_path = Path(validation_run) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["split"] != "val" or manifest["status"] != "completed":
        raise ValueError("Select a completed lesion validation run")
    lock = {
        "protocol": manifest["protocol"],
        "evaluation_lock_sha256": manifest["evaluation_lock_sha256"],
        "validation_run": str(Path(validation_run).resolve()),
        "validation_manifest_sha256": file_sha256(manifest_path),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as handle:
        json.dump(lock, handle, indent=2)
    return output_path


def run_paired_lesions(data_path, evaluation_lock, run_root, device, *, protocol=None, lesion_lock=None):
    """Run a draft on validation or use the reviewed protocol on held-out test images."""
    started = time.perf_counter()
    device = torch.device(device)
    data_path, evaluation_lock = Path(data_path), Path(evaluation_lock)
    locked_eval = json.loads(evaluation_lock.read_text())
    if locked_eval.get("format") != "organamnist_stage4_evaluation_v1":
        raise ValueError("Use an evaluation lock from Stage 4 validation")
    eval_hash = file_sha256(evaluation_lock)
    if (protocol is None) == (lesion_lock is None):
        raise ValueError("Choose validation with a draft protocol, or test with a lesion lock")
    split = "val"
    if lesion_lock is not None:
        locked_lesion = json.loads(Path(lesion_lock).read_text())
        if locked_lesion["evaluation_lock_sha256"] != eval_hash:
            raise ValueError("Use the same main evaluation lock as the lesion validation run")
        protocol = LesionProtocol(**locked_lesion["protocol"])
        split = "test"

    data_hash = file_sha256(data_path)
    if locked_eval["data_sha256"] != data_hash:
        raise ValueError("The data file differs from the main evaluation lock")
    data = load_data(data_path)
    settings = ReconstructionSettings(**locked_eval["settings"])
    measurement_spec = locked_eval["measurement"]
    mask = make_mask(measurement_spec["lines"], seed=measurement_spec["mask_seed"])
    noise_std = measurement_spec["noise_std"]
    case_pool = locked_eval["validation_case_ids"] if split == "val" else np.arange(len(data["test"]))
    count = protocol.validation_count if split == "val" else protocol.test_count
    sites, rejected_ids = select_sites(data[split], case_pool, count, protocol)
    references = data[split][[site.case_id for site in sites]]
    inserted, masks = create_insertions(references, sites, protocol)

    run_dir = create_run_dir(Path(run_root), f"paired_lesions_{split}")
    run_manifest = {
        "status": "started",
        "split": split,
        "data_sha256": data_hash,
        "data_path": str(data_path.resolve()),
        "evaluation_lock_path": str(evaluation_lock.resolve()),
        "evaluation_lock_sha256": eval_hash,
        "lesion_lock_sha256": file_sha256(lesion_lock) if lesion_lock is not None else None,
        "protocol": asdict(protocol),
        "measurement": measurement_spec,
        "measured_coefficients": int(mask.sum().item()),
        "measured_fraction": float(mask.float().mean().item()),
        "settings": locked_eval["settings"],
        "checkpoints": locked_eval["checkpoints"],
        "sites": [asdict(site) for site in sites],
        "rejected_case_ids_before_target_count": rejected_ids,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
    }
    write_json(run_dir / "manifest.json", run_manifest)
    np.savez_compressed(
        run_dir / "references.npz",
        case_ids=[site.case_id for site in sites],
        centers=[(site.row, site.col) for site in sites],
        control=references,
        low=inserted["low"],
        high=inserted["high"],
        lesion_mask=masks,
        mask=mask.cpu().numpy(),
    )

    insertion_rows, control_rows = [], []
    timings = []
    for checkpoint in locked_eval["checkpoints"]:
        seed = checkpoint["seed"]
        score_path, vae_path = Path(checkpoint["score_path"]), Path(checkpoint["vae_path"])
        validate_checkpoint_hashes(checkpoint, score_path, vae_path)
        reconstructor = build_reconstructor(
            data_path, score_path, vae_path, mask, device, settings, data=data, data_sha256=data_hash
        )
        measurements, outputs = {}, {}
        saved_arrays = {}
        diagnostics = {}
        for condition, images in {"control": references, **inserted}.items():
            y = measure(torch.from_numpy(images), mask, noise_std=noise_std, seed=seed + 2)
            if condition != "control":
                mapped_delta = measure(torch.from_numpy(images - references), mask)
                torch.testing.assert_close(
                    y - measurements["control"], mapped_delta, atol=5e-6, rtol=1e-5
                )
            measurements[condition] = y
            saved_arrays[f"{condition}_measurements"] = y.cpu().numpy()
            outputs[condition] = reconstructor.reconstruct(
                y, seed=seed + 1, noise_std=noise_std, methods=METHODS
            )
            diagnostics[condition] = {
                method: result.diagnostics for method, result in outputs[condition].items()
                if result.diagnostics is not None
            }
            for method, result in outputs[condition].items():
                saved_arrays[f"{condition}_{method}"] = result.images
                if result.samples is not None:
                    saved_arrays[f"{condition}_{method}_draws"] = result.samples
                if not np.isfinite(result.images).all() or (
                    result.samples is not None and not np.isfinite(result.samples).all()
                ):
                    raise FloatingPointError(f"Nonfinite reconstruction for {condition}/{method} seed {seed}")
                timings.append({
                    "seed": seed,
                    "condition": condition,
                    "method": method,
                    "seconds": result.seconds,
                })
        np.savez_compressed(run_dir / f"seed_{seed}.npz", **saved_arrays)
        write_json(run_dir / f"diagnostics_seed_{seed}.json", diagnostics)
        ins, ctrl = score_conditions(seed, sites, protocol, references, inserted, masks, measurements, outputs)
        insertion_rows.extend(ins)
        control_rows.extend(ctrl)
        write_figure(
            run_dir / f"paired_crops_seed_{seed}.png",
            protocol,
            sites[0],
            references[0],
            {contrast: images[0] for contrast, images in inserted.items()},
            outputs,
        )

    lesion_summary, control_summary = summaries(insertion_rows, control_rows)
    write_csv(run_dir / "inserted_cases.csv", insertion_rows)
    write_csv(run_dir / "control_cases.csv", control_rows)
    write_csv(run_dir / "inserted_by_seed.csv", lesion_summary)
    write_csv(run_dir / "controls_by_seed.csv", control_summary)
    write_csv(run_dir / "timing.csv", timings)
    score_rate = np.mean([
        row["preservation_rate"] for row in lesion_summary
        if row["method"] == "score" and row["view"] == "mean" and row["contrast"] == "low"
    ])
    vae_rate = np.mean([
        row["preservation_rate"] for row in lesion_summary if row["method"] == "vae" and row["contrast"] == "low"
    ])
    write_json(run_dir / "prediction.json", {
        "prediction": "The score sample mean preserves more low-contrast spots than the VAE",
        "comparison": "Mean preservation rate across matched seeds",
        "score_preservation_rate": float(score_rate),
        "vae_preservation_rate": float(vae_rate),
        "score_minus_vae_percentage_points": float(100 * (score_rate - vae_rate)),
        "prediction_held": bool(score_rate > vae_rate),
    })
    run_manifest.update(status="completed", total_seconds=time.perf_counter() - started)
    write_json(run_dir / "manifest.json", run_manifest)
    return run_dir
