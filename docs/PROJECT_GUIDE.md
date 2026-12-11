# Project guide and handoff

## 1. Purpose and scope

This project explores whether reconstruction-error and simple baseline scores can distinguish selected H1 noise transients (“glitches”) from quiet data in short, four-second windows. It was assembled as a research prototype using the O3a/O3b glitch catalogs and locally prepared Hanford data products. The project also contains exploratory O4 quiet-background comparisons and two post-hoc signal-injection studies.

It is not a production alert system, a validated gravitational-wave search, or evidence for a real astrophysical detection. The model output is an anomaly score. The final evaluation measures ranking and threshold behavior on the specific prepared data and labels described here.

**Project status:** code, frozen-model evaluation, recorded outputs, and handoff documentation are in place. The models and thresholds are frozen. Fine tuning is only an optional future-work idea (not part of this submission); any such choices would have to be made from training/validation data only. The final O3 test has already been inspected, so it must remain an audit/reporting set rather than a tuning set. A fresh independent labeled test set would be needed for a clean post-tuning performance claim.

## 2. Data, provenance, and preparation

The original notebooks use Google Colab/Drive, GWOSC data, and O3 glitch catalogs (the notebook records Zenodo record `5649212`). Optional `gwpy`/`gwosc` dependencies are listed in `requirements-data-prep.txt`. Outside Colab, adapt the Drive mounting and paths before attempting to rebuild the dataset; the notebooks are not a turnkey local data pipeline.

### Local data requirement

The analysis scripts use `data/ligo/full/dataset/`, which is excluded from Git because it contains large derived arrays. The prepared split files are:

| File pattern | Contents |
|---|---|
| `X_<split>.npy` | 128 × 128 time-frequency pictures used by the picture CNN and picture baseline |
| `W_<split>.npy` | 16,384-sample cleaned H1 strain windows used by the strain models and energy baseline |
| `meta_<split>.csv` | Row metadata aligned with the `X` and `W` arrays; includes at least `kind`, `label`, and `gps` for the analyses that use those fields |

Expected split names include `train`, `val`, `valg`, `test_o3a`, `test_o3b`, `o3b_matched`, and `o4a`. `valg` holds validation glitches; the ordinary validation split is quiet calibration data. `o3b_matched` and `o4a` are quiet-only comparison samples. Loaders check row alignment and trim a known excess tail if an upstream build left extra samples beyond the metadata rows; they print a note when this happens.

At 4096 Hz, each 16,384-sample window is four seconds. Dense and 1D convolutional models split it into 81 non-overlapping slices of 200 samples (50 ms); the remaining 184 samples are dropped by that slice operation. The source notebooks document the larger preparation process: quality-segment filtering, quiet-window selection, glitch association, band-limited strain products, and spectrogram construction. The generated arrays themselves are not in this repository, so a new machine needs the exact prepared dataset or must rebuild it from those notebook steps and original data sources. Rebuilding is a separate data-engineering task, not accomplished by cloning this code.

The final evaluation groups labels as defined in `src/common.py`:

- **Main in-band:** `Extremely_Loud`, `Koi_Fish`, `Blip`, `Scattered_Light`, `Blip_Low_Frequency`.
- **Other in-band:** `Tomte`, `Repeating_Blips`, `Fast_Scattering`.
- **Low-frequency (below the selected band):** `Low_Frequency_Burst`, `Low_Frequency_Lines`.
- Other/rare labels are retained separately in printed reports.

These categories encode the project’s selected analysis band and label grouping; they are not a universal taxonomy of glitches.

### Data and model artifacts are local

`.gitignore` excludes `data/`, the `runs/` working directory by default, and `.venv/`. Specific CSVs, plots, and the final-test marker are explicitly whitelisted. In practice, `runs/models/` includes checkpoints needed for inference but is not tracked. A reproducible handoff therefore requires the matching local dataset and checkpoint bundle in addition to this Git repository. The result CSVs are tracked, but they do not contain model weights or all individual scores.

## 3. Modeling and score definitions

All learned systems are autoencoders trained on quiet training examples. They minimize reconstruction error; the idea is that an unusual glitch may be reconstructed less accurately. This is a heuristic, not a guarantee: high noise energy alone can also signal an anomaly.

| Name | Input | Score / combination |
|---|---|---|
| `cnn` | Standardized 128 × 128 picture | Mean absolute pixel reconstruction error |
| `dense` | 200-sample strain slices | Slice reconstruction error, combined across 81 slices |
| `conv` | 200-sample strain slices | 1D convolutional autoencoder reconstruction error, combined across slices |
| `simple` | Standardized picture | Mean squared standardized pixel value; no training |
| `energy` | Standardized strain slices | Mean squared sample value per slice; no training |

For slice scores, `max` takes the highest slice score and `top5` averages the five highest slice scores. The energy, dense, and conv `max`/`top5` variants appear in the evaluation and injection results. The 2D CNN is evaluated with the picture score only.

Training normalization is fitted on the training split only. Training scripts choose the checkpoint by validation reconstruction loss; they do not need the final test data. The final evaluation loads these frozen names from `src/final_eval.py`:

- `cnn_z64_lr1e-3`
- `dense_173k`
- `conv1d_c16`

The dense and conv checkpoints are created by `src/train_dense.py`; the CNN checkpoint is created by `src/train_cnn.py`. Configuration JSONs are in `config/`. Other configs and run-log rows represent model-selection experiments, not additional frozen final models.

## 4. Evaluation protocol and metrics

`src/final_eval.py` calculates each alarm threshold as the 99th percentile of that method’s quiet validation scores. A threshold is then held fixed when reporting flagged fraction and false-alarm fraction. AUROC describes ranking across quiet and glitch examples and does not depend on a chosen alarm threshold. The final CSV also includes piece-bootstrap intervals for AUROC, flagged fraction, and false-alarm fraction for the reported glitch groups.

The test evaluation compared O3a and O3b. `runs/final_test_results.csv` is the tracked summary; the per-piece model scores (`runs/final_scores_*.npz`) are local and ignored. The guard file `runs/FINAL_TEST_DONE.txt` records the test evaluation and commit. The default `python src/final_eval.py` is a validation-only dry run; `--run-test` is guarded after the first run. Do not use `--again` to make tuning decisions or to replace the recorded headline evaluation.

### Results, in context

The tracked final summary includes the following main in-band AUROC and flagged fractions at validation-derived thresholds:

| Method | O3a AUROC / flagged | O3b AUROC / flagged |
|---|---:|---:|
| Simple picture score | 0.94 / 68% | 0.88 / 60% |
| Strain energy, max | 0.97 / 76% | 0.88 / 64% |
| Dense AE, max | 0.97 / 82% | 0.93 / 72% |
| Conv1D AE, max | 0.96 / 79% | 0.92 / 67% |
| Picture CNN | 0.90 / 66% | 0.86 / 57% |

The main group sizes are 374 O3a glitches and 440 O3b glitches. False alarms on the quiet portions are method- and period-dependent; for example, dense-max had about 1.3% O3a and 2.6% O3b false alarms in this test. Refer to the CSV for exact values and intervals. These are measurements on the project’s selected and prepared windows, not population-level estimates. Performance differences between periods and classes matter; the table should not be reduced to “the model detects glitches” without those qualifications.

## 5. Post-hoc analyses

These analyses were added after the frozen test evaluation. They do not tune or replace the original thresholds and must be reported as post-hoc.

### O4 quiet comparison (`src/o4_eval.py`)

The script derives thresholds from O3 validation quiet scores, applies them to O3b/O4a quiet-only samples, and reports false-alarm rate and median-score intervals using GPS-derived approximate 4096-second source-file clusters. It also calculates an O4a leave-one-source-file-out threshold-reset diagnostic. The files `runs/o4_quiet_comparison.csv` and `runs/o4_alarm_reset.csv` contain these outputs.

There are 30 approximate source files in the O4a quiet sample and 1,200 quiet windows. With the unchanged O3 validation thresholds, false-alarm rates ranged from 0.25% for energy-max to 5.9% for dense-max; CNN and simple score were 2.8% and 2.5%. This indicates score/background distribution shift for some methods. The cluster intervals are important because windows from the same source file are not independent. The source-file identities are approximated by flooring GPS time to a 4096-second block.

No O4 glitch labels are present in this project’s dataset. O4a analysis therefore cannot estimate O4 glitch AUROC, recall, or detection performance. The threshold-reset CSV is a post-hoc calibration diagnostic; it is not a replacement threshold used in the frozen evaluation.

### Synthetic signal injection (`src/inject_test.py`)

This adds normalized sine-Gaussian bursts and a leading-order inspiral chirp to copies of quiet whitened windows at several target signal strengths. It measures the share exceeding the unchanged validation alarm thresholds. Outputs are `runs/injection_results.csv` and `runs/injection_curves.png`.

These signal families are intentionally simplified. Their response does not establish CBC sensitivity or real-event performance.

### Simulated CBC injection pilot (`src/inject_realistic.py`)

This post-hoc pilot generates BNS, NSBH, and BBH waveform polarizations using Ripple (`IMRPhenomD` and `IMRPhenomD_NRTidalv2`), projects into H1 using sampled source geometry, and weights the waveform with representative published O3b/O4a H1 ASD curves. It injects into selected saved quiet whitened windows from five source-file groups per period, using the existing frozen scores and thresholds. Details and a manifest are in `runs/realistic_injection_results.csv`, `runs/realistic_injection_rho50.csv`, `runs/realistic_injection_manifest.csv`, and `runs/realistic_injection_curves.png`.

This is not raw-strain injection followed by file-specific PSD estimation and re-whitening. The ASD curves represent each observing period, rather than each source file, and the reported signal strength is a time-domain whitened-SNR proxy normalized to the individual window RMS, not an optimal matched-filter SNR. The pilot covers five file groups per period, so its percentages and file-cluster intervals are exploratory. A high simulated-signal flagging rate is not a real detection or a calibrated astrophysical sensitivity claim.

Reading the results (200 pieces and 5 source files per period; numbers from `runs/realistic_injection_results.csv`):

- **Always compare with the zero-signal row (SNR 0).** At SNR 0 nothing is injected, so that row is the false-alarm rate of the subset. For dense-max it is 4% on matched O3b and 12% on O4a (target about 1%); conv-max 3% and 5%; energy-max 0% and 1%. A flagged fraction near these values at low SNR is false alarms, not detection.
- **BBH:** at SNR 30, dense-max and conv-max flag 99-100% in both periods, energy-max 78% (O3b matched) and 82% (O4a). Half of the BBH injections are flagged (rho50) at SNR about 15-18 for dense-max/conv-max and about 26 for energy-max.
- **NSBH and BNS:** much weaker. At SNR 30, dense-max flags about 56% / 81% (NSBH) and 18% / 65% (BNS) for matched O3b / O4a. The O4a values include its higher false-alarm baseline. Top-5 scores and the energy control mostly stay near their baseline.
- **Why long signals look weak:** the models score 50 ms slices (maximum or top 5), and a 4 s piece shows only the final part of a long BNS inspiral, so energy is spread over many slices. This reflects the scoring rule as well as the physics.
- **SNR scale:** amplitude = SNR x the piece's standard deviation (about 0.6), applied to a unit-norm whitened template. It is not the same scale as the sine-Gaussian test in `inject_test.py` (which uses 0.88), so do not overlay the two. Distance is not modelled.
- `runs/realistic_injection_params.csv` (written by newer runs) lists the sampled parameters of every injection.

The ASD text files are downloaded/cached under `data/ligo/representative_asd/` and ignored by Git. The script contains their source URLs and downloads them when absent. The additional Python dependencies are listed in `requirements-realistic-injection.txt`.

## 6. Script guide and commands

Run commands from the project root. The examples assume `python` points to the active virtual environment. On Windows, create and activate one with:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install `requirements-realistic-injection.txt` only when reproducing the Ripple CBC pilot. PyTorch may need a platform-specific installation for CUDA; CPU operation is supported but training can be slower.

```powershell
python -m pip install -r requirements-realistic-injection.txt
```

| Script | Role | Main command / guard |
|---|---|---|
| `src/check_env.py` | Print Python and package availability | `python src\check_env.py` |
| `src/gpu_test.py` | Small CUDA availability/timing check | `python src\gpu_test.py` |
| `src/train_dense.py` | Train dense, conv1d, or configured LSTM strain AE; validation only | `python src\train_dense.py config\dense_173k.json` |
| `src/train_cnn.py` | Train picture CNN AE; validation only by default | `python src\train_cnn.py config\cnn_z64_lr1e-3.json` |
| `src/final_eval.py` | Validation dry run by default; final test is locked | `python src\final_eval.py` |
| `src/o4_eval.py` | Post-hoc O3b/O4a quiet comparison | `python src\o4_eval.py` |
| `src/inject_test.py` | Post-hoc simplified injections | `python src\inject_test.py` |
| `src/inject_realistic.py` | Post-hoc simulated CBC pilot | `python src\inject_realistic.py` |
| `src/drift_analysis.py` | Reanalyze saved final scores for period/class drift | `python src\drift_analysis.py` |
| `src/report_tables.py` | Format final results CSV for console | `python src\report_tables.py` |
| `src/score_strain.py` | Validation-only strain-energy baseline | `python src\score_strain.py` |
| `src/score_variants.py` | Validation-only CNN score variants | `python src\score_variants.py` |
| `src/score_latent.py` | Validation-only latent-distance experiment | `python src\score_latent.py` |

Some post-hoc scripts overwrite their named CSV/plot outputs when rerun. Preserve copies if you need to compare a new run with the tracked result. Model training writes the checkpoint under the config’s name and can overwrite local checkpoints; use a new run name when experimenting.

## 7. Optional future work: fine tuning (not part of this submission)

The original model-selection notes stopped broad architecture searches because the tested variants did not show a reliable improvement over strong simple baselines. If fine tuning is ever attempted, it should be narrow, predeclared, and validation-only:

1. Preserve the existing frozen model checkpoints, final CSV, final-test marker, and thresholds as the reference snapshot.
2. Choose one scientific change at a time (for example, training duration/learning rate, latent size, or a validation-selected aggregation/score). Avoid a broad search on the small glitch validation set.
3. Train from `train` and use `val` for reconstruction-loss stopping and `valg` for labeled validation comparisons. Do not evaluate test sets during selection.
4. Record each run’s config, seed, commit, validation metrics, and reason for keeping or dropping it. Prefer a new model/run name so frozen checkpoints remain intact.
5. Compare against `simple` and `energy-max` controls, not just against the other autoencoders. Report class-level results, false alarms, and uncertainty, not AUROC alone.
6. Once the selected version is finalized, a genuinely independent labeled dataset or future unseen observing period is needed for a clean performance evaluation. The existing O3 test result is already known and cannot serve as an untouched test for the updated model.

Fine tuning is optional future work, not a license to alter the frozen headline evaluation. The project may also need separate operational/scientific work if the goal later expands to real-time alerting or astrophysical search sensitivity.

## 8. Decision log

`docs/decisions.md` records prior model-selection outcomes and the post-hoc CBC pilot disclosure. Key conclusions include: CNN variants did not outperform the simpler reference; dense and conv models were similar on validation; a Gaussian density score on latent codes underperformed reconstruction error; the first LSTM trial failed to train; and complete GWAK-2-style reproduction was outside this single-detector setup. Treat those as the recorded experiment history rather than assumptions.
