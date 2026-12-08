# Stage 4 Fourier reconstruction

The project compares a score prior with PCA, VAE latent search, zero-filling, and conjugate completion. It uses 28 × 28 OrganAMNIST images with simulated Fourier measurements. The [paired-lesion notebook](notebooks/paired_lesion.ipynb) shows what the methods preserve, blur, or appear to invent at a selected site.

The [Stage 4 results](RESULTS.md) include the validation comparison, the measurement-conditioning ablation, and the held-out lesion test.

## Open the notebook

1. Create and activate the environment from the repository root.

   ```sh
   conda env create -f environment.yml
   conda activate genai-reconstruction
   ```

2. Open the notebook.

   ```sh
   jupyter lab stage_4/notebooks/paired_lesion.ipynb
   ```

3. Run the cells in order. The `example/` folder supplies one case, its reconstructions for all three seeds, and the summary counts from the 30-case test. The example runs on a CPU without training or checkpoints.

## Train and evaluate

1. Download the 28 × 28 `organamnist.npz` archive. Set `DATA` to its path. [Official MedMNIST distribution](https://zenodo.org/records/10519652)
2. Run the numerical checks. Use a CUDA-enabled PyTorch build on a GPU host.

   ```sh
   python stage_4/check_operators.py
   python stage_4/train_score.py --data "$DATA" --device cuda --checks-only
   ```

3. Train the score model for each seed. Each run creates a `checkpoint.pt` file under `stage_4/runs/`.

   ```sh
   for seed in 42 43 44; do
     python stage_4/train_score.py --data "$DATA" --device cuda --seed "$seed"
   done
   ```

4. Run validation with the three score checkpoints. Replace `SCORE42`, `SCORE43`, and `SCORE44` with their paths. The evaluator fits matching VAEs and saves the protocol and checkpoints in an evaluation lock. The lesion experiment used 50 updates per noise level.

   ```sh
   python stage_4/evaluate.py validate --data "$DATA" --device cuda --steps-per-level 50 \
     --score-checkpoints SCORE42 SCORE43 SCORE44
   ```

5. Use the selected `evaluation_lock.json` for the held-out comparison. Follow the optional section of the notebook to validate and lock a paired-lesion protocol before its held-out run.

   ```sh
   python stage_4/evaluate.py test --data "$DATA" --device cuda --lock path/to/evaluation_lock.json
   ```

## Data credit

The example and results figures use images from *MedMNIST v2* by Jiancheng Yang et al. under CC BY 4.0. The example arrays contain normalized pixels, artificial spot insertions, simulated Fourier measurements, and our reconstructions. [MedMNIST v2 citation and dataset](https://github.com/MedMNIST/MedMNIST#license-and-citation) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
