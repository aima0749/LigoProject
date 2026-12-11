# LIGO glitch scoring project

This repository is a research prototype for scoring short stretches of **Hanford (H1) strain data** and time-frequency pictures. It compares three autoencoders with simple, non-learning baselines, then records a frozen O3 test evaluation and post-hoc O4 background and signal-injection studies.

The project is organized and documented for continuation. **The next planned research task is controlled fine tuning using training and validation data only.** The frozen test sets have already been evaluated; do not use them to choose models, preprocessing, score rules, or alarm levels. O4a has no glitch labels in this local dataset, so O4a results describe quiet-background score behavior only.

Read [the project guide](docs/PROJECT_GUIDE.md) for the full method, file map, data requirements, interpretation, and safe continuation procedure. Experiment decisions and post-hoc disclosures are in [docs/decisions.md](docs/decisions.md).

## Current state

- Frozen models selected for the final comparison: `cnn_z64_lr1e-3`, `dense_173k`, and `conv1d_c16`.
- Non-learning references: a picture-based score and strain-energy scores.
- Final O3 test evaluation is recorded in `runs/final_test_results.csv`; `runs/FINAL_TEST_DONE.txt` records that the test has been opened.
- Post-hoc quiet-only O3b/O4a comparisons are in `runs/o4_quiet_comparison.csv` and `runs/o4_alarm_reset.csv`.
- Synthetic sine-Gaussian/chirp injections and a separate simulated compact-binary-coalescence (CBC) pilot are recorded under `runs/`.
- Dataset arrays, trained checkpoints, and representative ASD source files are local inputs and are intentionally not committed. See the data setup section in the project guide.

## Repository map

| Path | Purpose |
|---|---|
| `src/common.py` | Shared paths, split loading, normalization, picture score, and run logging |
| `src/train_dense.py` | Train dense, 1D convolutional, or LSTM autoencoders on strain slices |
| `src/train_cnn.py`, `src/models.py` | Train and define the picture CNN autoencoder |
| `src/final_eval.py` | Validation dry run and guarded final evaluation of frozen models |
| `src/o4_eval.py` | Post-hoc quiet-background comparison for O3b/O4a |
| `src/inject_test.py` | Post-hoc synthetic sine-Gaussian and leading-order chirp injections |
| `src/inject_realistic.py` | Post-hoc simulated CBC injections using Ripple waveforms |
| `src/drift_analysis.py` | Post-hoc score and alarm drift analysis on saved final test scores |
| `src/score_strain.py`, `src/score_variants.py`, `src/score_latent.py` | Validation-only score and representation experiments |
| `src/report_tables.py` | Print compact tables from the saved final evaluation CSV |
| `config/` | Training configurations, including alternatives considered during model selection |
| `notebooks/` | Data assembly, preprocessing, and exploratory notebook work |
| `runs/` | Tracked result tables, plots, run log, and final-test lock record |
| `docs/PROJECT_GUIDE.md` | Detailed technical and operational handoff |

## Environment and inputs

Use a Python environment with the base packages in `requirements.txt`. PyTorch installation can differ by operating system and CUDA setup; if needed, install the build appropriate for your machine from the official PyTorch instructions, then install the remaining requirements. The CBC pilot has extra dependencies in `requirements-realistic-injection.txt`. Rebuilding the dataset from the notebooks additionally uses `requirements-data-prep.txt` and Google Colab, or equivalent manual changes to the notebook Drive setup.

The scripts expect the assembled dataset at:

```text
data/ligo/full/dataset/
```

It must contain `X_<split>.npy`, `W_<split>.npy`, and `meta_<split>.csv` for the splits described in the project guide. Frozen checkpoint files are expected under `runs/models/`. These large/local artifacts are ignored by Git, so a fresh clone alone is not enough to reproduce model scoring. Do not replace a frozen checkpoint with a newly trained one while claiming to reproduce the saved final results.

## Commands

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Validation-only training examples (these write checkpoints/history under `runs/models/`):

```powershell
python src\train_dense.py config\dense_173k.json
python src\train_dense.py config\conv1d_c16.json
python src\train_cnn.py config\cnn_z64_lr1e-3.json
```

The final evaluation script is protected by `runs/FINAL_TEST_DONE.txt`. Its default invocation is a **validation dry run**:

```powershell
python src\final_eval.py
```

Do not pass `--run-test` for routine development. The test sets are already opened, and a second test run would be post-hoc rather than a clean final evaluation. O4 and injection scripts are also post-hoc and are described in the guide; run them only when intentionally reproducing those analyses.

## Main interpretation

The saved O3 test tables show that score behavior varies by epoch and glitch group. In O3a, the simple strain-energy control and learned strain autoencoders rank the main in-band glitch group well; O3b results are lower and method-dependent. O4a applies O3 validation alarm levels to quiet pieces and shows distribution shift / elevated false alarms for some scores. Because there are no O4 glitch labels here, it cannot show O4 glitch-detection performance. Injection runs measure responses to simulated signals only and are not real-event detections or calibrated astrophysical sensitivity estimates.

For metric definitions, numerical results, limitations, and the remaining fine-tuning protocol, see [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md).
