# Stage 4 results

Stage 4 uses 28 × 28 OrganAMNIST images. The simulation retains seven rows of the centered Fourier transform, or 196 of 784 complex coefficients. It adds no measurement noise. The score mean averages four reconstruction draws.

## Reconstruction on validation images

Each method reconstructed the same 200 validation images with seeds 42, 43, and 44. We used the validation split to select the sampler settings. PSNR uses a data range of 1. MMD² compares the reconstruction batch with a separate set of validation images with matching organ label counts. It uses a Gaussian kernel on PCA features from the training split.

| Method | MSE ↓ | PSNR ↑ (dB) | MMD² ↓ |
| --- | ---: | ---: | ---: |
| Zero-filling | 0.02146 | 16.99 ± 0.00 | 0.00259 |
| Conjugate completion | 0.01832 | 17.69 ± 0.00 | 0.00174 |
| Rank-32 PCA | 0.02886 | 15.76 ± 0.01 | 0.00182 |
| VAE latent search | 0.03680 | 14.60 ± 0.03 | 0.00382 |
| Score mean | 0.01491 | 18.69 ± 0.11 | 0.00150 |
| Score mean without measurement conditioning | 0.11370 | 9.92 ± 0.09 | 0.06065 |

PSNR shows the mean and standard deviation across seeds. The CSV gives the unrounded means and standard deviations for all metrics.

[Metrics and timing](results/validation/summary.csv) · [Reconstructions at seed 42](results/validation/comparison_seed42.png) · [Run settings](results/validation/metadata.json)

## Artificial spots on held-out images

We reconstructed 30 held-out images with three seeds. Each image had an original version and two versions with a spot at the same site. The faint and brighter spots added 0.12 and 0.24 to the center pixel. We added the spots before the Fourier transform and used the same measurement mask for all versions.

| Method | Spot | Kept | Weaker or spread out | Missed | Unclear |
| --- | --- | ---: | ---: | ---: | ---: |
| Zero-filling | Faint | 0 | 90 | 0 | 0 |
| Zero-filling | Brighter | 0 | 90 | 0 | 0 |
| Rank-32 PCA | Faint | 0 | 90 | 0 | 0 |
| Rank-32 PCA | Brighter | 0 | 90 | 0 | 0 |
| VAE latent search | Faint | 0 | 6 | 81 | 3 |
| VAE latent search | Brighter | 0 | 6 | 83 | 1 |
| Score mean | Faint | 14 | 68 | 0 | 8 |
| Score mean | Brighter | 11 | 70 | 0 | 9 |

We predicted that the score mean would keep more faint spots than the VAE. It kept 14 of 90 compared with zero of 90 for the VAE. The labels use the change between the two reconstructions at the same site. A kept spot produces a strong response near the original footprint. A missed spot produces little of the expected brightness pattern.

The control check flagged possible new spots at 0 of 48 eligible site–seed combinations for zero-filling, 6 for PCA, 2 for the VAE, and 2 for the score mean. The 48 combinations come from 16 original sites across three seeds. The check covers the selected insertion site in each image.

[Insertion counts by seed](results/lesion_test/inserted_by_seed.csv) · [Control counts by seed](results/lesion_test/controls_by_seed.csv) · [Prediction](results/lesion_test/prediction.json) · [Example crops and differences](results/lesion_test/paired_crops_seed_42.png)

[Insertion scores by case](results/lesion_test/inserted_cases.csv) · [Control scores by case](results/lesion_test/control_cases.csv) · [Timing](results/lesion_test/timing.csv) · [Run settings](results/lesion_test/metadata.json)

See the [usage guide](USAGE.md) for run instructions and MedMNIST attribution.
