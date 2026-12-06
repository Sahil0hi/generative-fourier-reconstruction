"""Shared Stage 4 methods for masked, centered Fourier measurements."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from common import file_sha256, fft2c, ifft2c, load_data, measurement_score
from score_model import load_score_checkpoint


@dataclass(frozen=True)
class ReconstructionSettings:
    pca_rank: int = 32
    pca_ridge: float = 0.01
    vae_restarts: int = 4
    vae_steps: int = 250
    vae_lr: float = 0.03
    chains: int = 4
    steps_per_level: int = 20
    step_ratio: float = 0.08
    gamma_scale: float = 1.0
    variance_floor: float = 1e-6
    batch_size: int = 16

    def __post_init__(self):
        sizes = (self.pca_rank, self.vae_restarts, self.vae_steps,
                 self.chains, self.steps_per_level, self.batch_size)
        real_settings = (self.vae_lr, self.step_ratio, self.gamma_scale, self.variance_floor)
        if any(not isinstance(value, int) or value < 1 for value in sizes):
            raise ValueError("Reconstruction counts must be positive integers.")
        if not np.all(np.isfinite(real_settings)) or min(real_settings) <= 0:
            raise ValueError("Learning rate, step ratio, gamma scale and variance floor must be positive.")
        if not np.isfinite(self.pca_ridge) or self.pca_ridge < 0:
            raise ValueError("PCA ridge must be finite and nonnegative.")


@dataclass
class ReconstructionResult:
    images: np.ndarray
    seconds: float
    samples: np.ndarray | None = None
    diagnostics: dict | None = None


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class Stage3VAE(nn.Module):
    """Stage 3's 32-dimensional VAE, with the same parameter names and layout."""

    latent_dim = 32

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(784, 256), nn.ReLU(),
                                     nn.Linear(256, 128), nn.ReLU())
        self.mean = nn.Linear(128, self.latent_dim)
        self.logvar = nn.Linear(128, self.latent_dim)
        self.decoder = nn.Sequential(nn.Linear(self.latent_dim, 128), nn.ReLU(),
                                     nn.Linear(128, 256), nn.ReLU(),
                                     nn.Linear(256, 784), nn.Sigmoid())

    def encode(self, images):
        features = self.encoder(images)
        return self.mean(features), self.logvar(features)

    def forward(self, images):
        mean, logvar = self.encode(images)
        z = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        return self.decoder(z), mean, logvar


def fit_vae(train_images, validation_images, seed, device, checkpoint_path,
            train_ids, data_sha256):
    """Refit the Stage 3 architecture and objective on the score model's train IDs."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    vae = Stage3VAE().to(device)
    train = torch.from_numpy(train_images.reshape(-1, 784))
    validation = torch.from_numpy(validation_images.reshape(-1, 784)).to(device)
    loader = DataLoader(train, batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
    training = []
    for epoch in range(1, 31):
        synchronize(device)
        start = perf_counter()
        vae.train()
        summed_loss = torch.zeros((), device=device)
        for images in loader:
            images = images.to(device)
            reconstruction, mean, logvar = vae(images)
            bce = F.binary_cross_entropy(reconstruction, images, reduction="sum")
            kl = -0.5 * (1 + logvar - mean.square() - logvar.exp()).sum()
            loss = (bce + kl) / len(images)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            summed_loss += loss.detach() * len(images)
        vae.eval()
        with torch.no_grad():
            val_mse = (vae.decoder(vae.encode(validation)[0]) - validation).square().mean()
        loss_value = summed_loss.item() / len(train)
        mse_value = val_mse.item()
        if not np.isfinite(loss_value) or not np.isfinite(mse_value):
            raise FloatingPointError(f"VAE loss is nonfinite at epoch {epoch}.")
        training.append({"epoch": epoch, "loss_per_image": loss_value,
                         "validation_mse": mse_value, "seconds": perf_counter() - start})
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.exists():
        raise FileExistsError(checkpoint_path)
    torch.save({"state_dict": vae.cpu().state_dict(), "seed": int(seed),
                "train_ids": torch.as_tensor(train_ids, dtype=torch.int64),
                "data_sha256": data_sha256, "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "training": training}, checkpoint_path)
    return training


class Reconstructor:
    """Hold trained priors and one acquisition operator for repeated evaluations."""

    def __init__(self, train_images, model, sigmas, vae, mask, device, settings, seed):
        self.model = model.requires_grad_(False).eval()
        self.vae = vae.requires_grad_(False).eval()
        self.sigmas = tuple(float(sigma) for sigma in sigmas)
        if (not self.sigmas or not np.all(np.isfinite(self.sigmas))
                or self.sigmas[-1] <= 0
                or any(a <= b for a, b in zip(self.sigmas, self.sigmas[1:]))):
            raise ValueError("The checkpoint noise schedule must be finite, positive and descending.")
        self.device = torch.device(device)
        mask_cpu = torch.as_tensor(mask, dtype=torch.bool, device="cpu")
        if mask_cpu.shape != (28, 28) or not mask_cpu.any():
            raise ValueError("Reconstruction requires a nonempty 28 by 28 mask.")
        self.mask = mask_cpu.to(self.device)
        self.settings = settings
        # In a centered spectrum, all axes reflect around their DC index.
        size = self.mask.shape[0]
        partner = (-torch.arange(size, device=self.device) + 2 * (size // 2)) % size
        self.conjugate_indices = partner
        self.fillable = ~self.mask & self.mask[partner][:, partner]
        pca = PCA(n_components=settings.pca_rank, svd_solver="randomized", random_state=seed)
        pca.fit(train_images.reshape(-1, 784))
        mean = torch.from_numpy(pca.mean_.reshape(28, 28)).double()
        basis = torch.from_numpy(pca.components_.reshape(-1, 28, 28)).double()
        mean_measured = fft2c(mean)[mask_cpu]
        basis_measured = fft2c(basis)[:, mask_cpu].T
        design = torch.cat((basis_measured.real, basis_measured.imag), dim=0)
        # Precompute the Stage 3 ridge solve from the training-fitted basis and mask.
        if settings.pca_ridge > 0:
            penalty = settings.pca_ridge ** 0.5 * torch.eye(settings.pca_rank, dtype=design.dtype)
            inverse = torch.linalg.pinv(torch.cat((design, penalty)), rtol=1e-10)[:, :len(design)]
        else:
            inverse = torch.linalg.pinv(design, rtol=1e-10)
        self.pca_mean = mean.to(self.device, torch.float32)
        self.pca_basis = basis.to(self.device, torch.float32)
        self.pca_mean_measured = mean_measured.to(self.device, torch.complex64)
        self.pca_inverse = inverse.to(self.device, torch.float32)

    def _pca(self, y):
        target = y[:, self.mask] - self.pca_mean_measured
        stacked = torch.cat((target.real, target.imag), dim=-1)
        coefficients = stacked @ self.pca_inverse.T
        return self.pca_mean + (coefficients @ self.pca_basis.flatten(1)).reshape_as(y)

    def _vae(self, y, seed):
        """Use the measured residual to choose a latent restart, as in Stage 3."""
        settings = self.settings
        generator = torch.Generator().manual_seed(seed)
        starts = torch.randn(len(y), settings.vae_restarts, self.vae.latent_dim,
                             generator=generator)
        reconstructions = []
        selected_losses = []
        for y_batch, start in zip(y.split(settings.batch_size), starts.split(settings.batch_size)):
            observed = y_batch[:, self.mask]
            z = start.to(self.device).requires_grad_()
            optimizer = torch.optim.Adam([z], lr=settings.vae_lr)
            best_loss = torch.full(z.shape[:2], float("inf"), device=self.device)
            best_z = torch.zeros_like(z)
            # Do not use reference pixels to choose a restart or step.
            with torch.enable_grad():
                for step in range(settings.vae_steps + 1):
                    decoded = self.vae.decoder(z).reshape(*z.shape[:2], 28, 28)
                    predicted = fft2c(decoded)[..., self.mask]
                    loss = (predicted - observed[:, None]).abs().square().mean(-1)
                    with torch.no_grad():
                        best_z.copy_(torch.where((loss < best_loss)[..., None], z, best_z))
                        best_loss.copy_(torch.minimum(loss, best_loss))
                    if step < settings.vae_steps:
                        optimizer.zero_grad(set_to_none=True)
                        loss.sum().backward()
                        optimizer.step()
            with torch.no_grad():
                selected_loss, restart = best_loss.min(dim=1)
                if not torch.isfinite(selected_loss).all():
                    raise FloatingPointError("VAE latent search produced a nonfinite residual.")
                selected = best_z[torch.arange(len(z), device=self.device), restart]
                reconstructions.append(self.vae.decoder(selected).reshape(-1, 28, 28))
                selected_losses.append(selected_loss)
        return torch.cat(reconstructions), torch.cat(selected_losses)

    @torch.no_grad()
    def _score(self, y, seed, noise_std, conditioned):
        """Sample with a real-image version of the paper's annealed likelihood."""
        settings = self.settings
        random_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        generator = torch.Generator(device=random_device).manual_seed(seed)

        def normal(shape):
            return torch.randn(shape, device=random_device, generator=generator).to(self.device)

        diagnostics = torch.zeros((len(self.sigmas), 3), device=self.device)
        chunks = []
        for y_batch in y.split(settings.batch_size):
            observed = y_batch.repeat_interleave(settings.chains, dim=0)
            # Data-independent initialization keeps the conditioning ablation fair.
            x = 0.5 + self.sigmas[0] * normal(observed.shape)
            for level, sigma in enumerate(self.sigmas):
                sigma_batch = x.new_full((len(x),), sigma)
                eta = settings.step_ratio * sigma ** 2
                variance = noise_std ** 2 + max((settings.gamma_scale * sigma) ** 2,
                                                settings.variance_floor)
                for _ in range(settings.steps_per_level):
                    prior = self.model.score(x[:, None], sigma_batch)[:, 0]
                    if conditioned:
                        data_gradient = measurement_score(x, observed, self.mask, variance)
                        drift = prior + data_gradient
                    else:
                        data_gradient = torch.zeros_like(prior)
                        drift = prior
                    x = x + eta * drift + (2 * eta) ** 0.5 * normal(x.shape)
                diagnostics[level, 0] += prior.flatten(1).norm(dim=1).sum()
                diagnostics[level, 1] += data_gradient.flatten(1).norm(dim=1).sum()
                residual = (fft2c(x)[:, self.mask] - observed[:, self.mask]).abs().square()
                diagnostics[level, 2] += residual.mean(-1).sum()
            if not torch.isfinite(x).all():
                raise FloatingPointError("Score sampler diverged. Inspect step size on validation cases.")
            # Bound only the final reported draws. The annealed state stays unconstrained.
            chunks.append(x.clamp(0, 1).reshape(-1, settings.chains, 28, 28).cpu())
        draws = torch.cat(chunks).numpy()
        diagnostic_rows = (diagnostics / (len(y) * settings.chains)).cpu().tolist()
        return draws, {
            "conditioned": conditioned,
            "levels": [{"sigma": sigma, "prior_l2": row[0], "data_l2": row[1],
                        "mean_squared_measurement_residual": row[2]}
                       for sigma, row in zip(self.sigmas, diagnostic_rows)],
        }

    def reconstruct(self, y, seed, noise_std=0.0, ablation=False, *, methods=None):
        """Reconstruct each requested method from the same complex acquisitions."""
        raw = torch.as_tensor(y, device=self.device)
        if not raw.is_complex() or raw.ndim != 3 or raw.shape[1:] != (28, 28) or not len(raw):
            raise ValueError("Expected nonempty complex measurements shaped [cases, 28, 28].")
        if not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError("Acquisition noise SD must be finite and nonnegative.")
        if not torch.isfinite(raw).all():
            raise ValueError("Measurements must be finite.")
        y = raw.to(torch.complex64) * self.mask
        if methods is None:
            methods = ("zero_fill", "pca", "vae", "score")
        methods = tuple(methods) + (("score_no_conditioning",) if ablation else ())
        results = {}
        for name in methods:
            synchronize(self.device)
            start = perf_counter()
            samples, diagnostics = None, None
            if name == "zero_fill":
                images = ifft2c(y).real.cpu().numpy()
            elif name == "conjugate_fill":
                partner = self.conjugate_indices
                mirrored = y[:, partner, :][:, :, partner].conj()
                completed = torch.where(self.fillable, mirrored, y)
                images = ifft2c(completed).real.cpu().numpy()
            elif name == "pca":
                images = self._pca(y).cpu().numpy()
            elif name == "vae":
                images, losses = self._vae(y, seed)
                images = images.cpu().numpy()
                diagnostics = {"selected_restart_residual": losses.cpu().tolist()}
            elif name in ("score", "score_no_conditioning"):
                samples, diagnostics = self._score(y, seed, noise_std, conditioned=name == "score")
                images = samples.mean(axis=1)
            else:
                raise ValueError(f"Unknown reconstruction method: {name}")
            synchronize(self.device)
            results[name] = ReconstructionResult(images, perf_counter() - start, samples, diagnostics)
        return results


def build_reconstructor(data_path, score_checkpoint, vae_checkpoint, mask, device, settings,
                        *, data=None, data_sha256=None):
    """Load matching checkpoint bundles and fit the training-only PCA prior."""
    device = torch.device(device)
    data = load_data(data_path) if data is None else data
    digest = file_sha256(data_path) if data_sha256 is None else data_sha256
    score, score_info = load_score_checkpoint(score_checkpoint, device)
    vae_info = torch.load(vae_checkpoint, map_location="cpu", weights_only=True)
    if digest != score_info["data_sha256"] or digest != vae_info["data_sha256"]:
        raise ValueError("The score and VAE checkpoints must match the selected dataset archive.")
    if int(score_info["seed"]) != int(vae_info["seed"]):
        raise ValueError("The score and VAE checkpoints must use the same training seed.")
    score_ids = torch.as_tensor(score_info["train_ids"]).cpu().numpy()
    vae_ids = torch.as_tensor(vae_info["train_ids"]).cpu().numpy()
    if not np.array_equal(score_ids, vae_ids):
        raise ValueError("The score and VAE checkpoints must use identical training IDs.")
    if (score_ids.ndim != 1 or score_ids.dtype.kind not in "iu" or len(score_ids) == 0
            or score_ids.min() < 0 or score_ids.max() >= len(data["train"])
            or len(np.unique(score_ids)) != len(score_ids)):
        raise ValueError("The checkpoint has invalid training IDs.")
    vae = Stage3VAE().to(device)
    vae.load_state_dict(vae_info["state_dict"])
    return Reconstructor(data["train"][score_ids], score, score_info["sigmas"], vae, mask,
                         device, settings, int(score_info["seed"]))
