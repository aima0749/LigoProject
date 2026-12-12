# Project guide

## Purpose

This project scores short Hanford (H1) strain windows and time-frequency pictures for anomalous behavior. Dense, Conv1D, and CNN autoencoders are trained on quiet data. Reconstruction error is compared with a simple picture score and a strain-energy score. The study supports detector-characterisation work, open-data research, and student learning.

## Data and provenance

H1 strain is sourced from the Gravitational-Wave Open Science Center (GWOSC). The glitch labels are Gravity Spy O1–O3b classifications in [Zenodo record 5649212](https://zenodo.org/records/5649212). Both sources state CC BY 4.0 terms; see the [GWOSC acknowledgement page](https://gwosc.org/acknowledgement/) and the Zenodo record. Cite the Gravity Spy release and GWOSC when reusing the data.

The analysis expects local files under `data/ligo/full/dataset/`:

| Pattern | Role |
|---|---|
| `X_<split>.npy` | Prepared time-frequency pictures |
| `W_<split>.npy` | Prepared H1 strain windows |
| `meta_<split>.csv` | Row-aligned kind, label, and GPS metadata |

The metadata files define `train`, `val`, `valg`, `test_o3a`, `test_o3b`, `o3b_matched`, and `o4a`. The prepared local dataset's exact row counts are in those metadata CSVs. Training and validation are time-separated from the O3 evaluation splits. The matched O3b and O4a sets are used for quiet-background comparisons. Arrays are not stored in Git.

The notebooks document the Colab/Drive preparation workflow. For a local rebuild, install `requirements-data-prep.txt` and adapt the notebook's Drive mount and paths. The notebooks are not invoked by the model scoring scripts.

## Models and score rules

The frozen model names are `cnn_z64_lr1e-3`, `dense_173k`, and `conv1d_c16`. The dense and Conv1D networks score strain slices; the CNN scores prepared pictures. Training uses quiet training examples, with normalization fitted on training data and reconstruction loss monitored on validation data. Per-window scores aggregate slice errors with maximum or top-five mean. The picture baseline is a mean squared standardized pixel value; the strain-energy baseline is a mean squared standardized sample value aggregated by maximum or top-five mean.

The final validation alarm values are printed by `python src\final_eval.py`. The script's default mode is validation-only. Frozen checkpoints are expected under `runs/models/`; local checkpoints are ignored by Git and must be supplied from the matching project bundle.

## Results

Main in-band results below are read from `runs/final_test_results.csv`. AUROC intervals and flagged fractions use that CSV's saved fields.

| Method | O3a AUROC (95% interval) | O3a flagged | O3b AUROC (95% interval) | O3b flagged |
|---|---:|---:|---:|---:|
| Picture CNN | 0.905 (0.886–0.925) | 66.0% | 0.860 (0.836–0.883) | 56.8% |
| Simple picture | 0.937 (0.921–0.952) | 68.4% | 0.881 (0.859–0.901) | 60.0% |
| Strain energy, max | 0.973 (0.961–0.982) | 75.9% | 0.879 (0.857–0.901) | 64.3% |
| Dense AE, max | 0.968 (0.957–0.978) | 82.4% | 0.927 (0.910–0.943) | 72.0% |
| Conv1D AE, max | 0.960 (0.945–0.973) | 79.1% | 0.924 (0.906–0.940) | 67.0% |

Dense-max quiet false alarms are 4.14% on matched O3b and 5.92% on O4a; strain-energy max gives 0.09% and 0.25%. Intervals and source-file counts are in `runs/o4_quiet_comparison.csv`.

The O4a leave-one-source-file-out reset diagnostic changes dense-max false alarms from 5.92% to 1.25% (95% interval 0.25–2.58%). Source: `runs/o4_alarm_reset.csv`. The O3a-class-mix-adjusted dense-max AUROC is 0.97 (0.96–0.98) on O3a and 0.95 (0.94–0.96) on O3b; excluding Scattered_Light gives 0.99 (0.98–0.99) and 0.98 (0.97–0.99). Source: `runs/drift_analysis_output.txt`.

Seed robustness for dense-max: validation AUROCs are 0.961, 0.951, and 0.952 for the frozen model and two new seeds. O4a quiet false-alarm rates are 5.92%, 5.58%, and 5.58%; file-cluster intervals are in `runs/seed_check.csv`.

The simulated compact-binary injection pilot uses Ripple waveforms and a proxy amplitude. For BBH dense-max, the flagged fraction is 3.5% at the zero-signal baseline and 100% at proxy SNR 30 on matched O3b; for O4a it is 12% and 100%. Source: `runs/realistic_injection_results.csv`. The manifest records the selected background files (`runs/realistic_injection_manifest.csv`) and the sampled source parameters are recorded per injection in `runs/realistic_injection_params.csv`.

## Additional analyses and decisions

The frozen test evaluation was recorded in `runs/final_test_results.csv`. The test lock timestamp and commit are in `runs/FINAL_TEST_DONE.txt`. The original models and thresholds remain the reported reference. Later drift, seed, and simulated-injection outputs are additional analyses (post-hoc), not model-selection results.

| Analysis | Script | Output |
|---|---|---|
| O3a/O3b class and alarm drift | `src/drift_analysis.py` | `runs/drift_analysis_output.txt` |
| O3b/O4a quiet comparison | `src/o4_eval.py` | `runs/o4_quiet_comparison.csv`, `runs/o4_alarm_reset.csv` |
| Simplified synthetic injections | `src/inject_test.py` | `runs/injection_results.csv`, `runs/injection_curves.png` |
| Simulated CBC injection response | `src/inject_realistic.py` | `runs/realistic_injection_results.csv`, `runs/realistic_injection_rho50.csv`, `runs/realistic_injection_manifest.csv`, `runs/realistic_injection_params.csv` |
| Seed check | `src/seed_check.py` | `runs/seed_check.csv` |

The analysis decision history is in `docs/decisions.md`.

## Installation and reproduction

From the repository root, create a virtual environment and install `requirements.txt`. Install `requirements-realistic-injection.txt` for CBC injections and `requirements-data-prep.txt` for notebook data preparation. Select a PyTorch build suitable for the local platform if a platform-specific wheel is needed.

Report generation from existing CSVs:

```powershell
python src\make_report_tables.py
python src\make_figures.py
python src\make_summary.py
```

The prepared data and frozen model bundle must already be installed locally. `python src\final_eval.py` runs only the validation dry run; do not use `--run-test` or `--again`. `run_all.ps1` reproduces a broader workflow that includes seed training and optional adaptation. It logs progress in `runs/run_all_log.txt` and stops on the first failure.

## Repository map

| Path | Purpose |
|---|---|
| `src/` | Shared loading, training, scoring, analysis, and report scripts |
| `config/` | Training configurations |
| `notebooks/` | Dataset preparation and exploratory work |
| `runs/` | Saved outputs and local model checkpoints |
| `data/` | Local prepared dataset, excluded from Git |
| `docs/` | This guide, decisions, number check, and result summary |

## References

- Glanzer et al., *Data quality up to the third observing run of Advanced LIGO: Gravity Spy glitch classifications*, [Gravity Spy release](https://zenodo.org/records/5649212).
- Zevin et al., *Gravity Spy: Integrating Advanced LIGO Detector Characterization, Machine Learning, and Citizen Science*, [paper](https://arxiv.org/abs/1611.04596).
- Raikman et al., *GWAK: Gravitational-Wave Anomalous Knowledge with Recurrent Autoencoders*, [paper](https://arxiv.org/abs/2309.11537). This project is GWAK-style and does not claim to be GWAK.
- [GWOSC acknowledgement and license](https://gwosc.org/acknowledgement/); [GWAK 2.0 repository and MIT license](https://github.com/ML4GW/gwak).
