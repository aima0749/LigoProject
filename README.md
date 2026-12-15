# Unsupervised Glitch Detection in LIGO Data with Autoencoders

*Provisional title; the team should confirm it before submission.*

An unsupervised anomaly-scoring study on Hanford strain and time-frequency pictures, comparing autoencoders with simple no-learning baselines.

## Team and contributions

Course project for Dr. Sohail Iqbal. Team members should confirm their contribution roles and missing registration numbers before submission.

| Member | Registration | Contribution |
|---|---|---|
| Tatheer Aima Naqvi | 542154 | Data and Measurement |
| Simrah Ahmed | 544211 | Models and Training |
| Zainab Saghir | 550883 |  Drift, Injection and Reporting |

## Problem and users

Short instrumental noise bursts, called glitches, can obscure useful gravitational-wave data. Hand labeling requires expert and volunteer time. This project asks whether models trained only on quiet data can rank unusual H1 windows by reconstruction error. Intended users are detector-characterisation and data-analysis teams, researchers, and students working with open LIGO data.

## Why autoencoders

An autoencoder learns to rebuild examples from quiet training data. A high reconstruction error is used as an anomaly score, so glitch labels are not needed for model training. We compare dense and 1D-convolutional autoencoders on strain slices and a CNN autoencoder on spectrogram pictures. This is an anomaly-scoring heuristic; it does not establish a gravitational-wave detection.

## Data

- **Strain source:** Hanford (H1) open data from the Gravitational-Wave Open Science Center (GWOSC), accessed during project data preparation with `gwpy`/`gwosc`.
- **Glitch labels:** Gravity Spy classifications for O1â€“O3b, [Zenodo record 5649212](https://zenodo.org/records/5649212). The record is licensed CC BY 4.0. GWOSC data is released under CC BY 4.0; follow its [acknowledgement guidance](https://gwosc.org/acknowledgement/).
- **Prepared local dataset:** `data/ligo/full/dataset/`, with aligned `X_<split>.npy`, `W_<split>.npy`, and `meta_<split>.csv` files. Exact local row counts can be checked in the corresponding metadata CSVs. The data arrays are not included in this repository.
- **Splits:** `train`, `val`, `valg`, `test_o3a`, `test_o3b`, `o3b_matched`, and `o4a`. Training and calibration are time-separated from the held-out O3 periods. `valg` contains validation glitches. The matched O3b and O4a samples support quiet-background comparisons.
- **Data access:** obtain the public inputs from GWOSC and Gravity Spy, then recreate the prepared arrays using the notebooks and project guide. The notebooks use a Colab/Drive workflow and need environment-specific path setup. The prepared arrays are local inputs and are not downloadable from this repository.

Prepared split sizes, checked against the metadata CSVs:

| Split | Rows | Source |
|---|---:|---|
| Train | 7,627 | `data/ligo/full/dataset/meta_train.csv` |
| Validation quiet | 1,200 | `data/ligo/full/dataset/meta_val.csv` |
| Validation glitches | 136 | `data/ligo/full/dataset/meta_valg.csv` |
| O3a test | 1,739 | `data/ligo/full/dataset/meta_test_o3a.csv` |
| O3b test | 1,760 | `data/ligo/full/dataset/meta_test_o3b.csv` |
| Matched O3b quiet | 1,160 | `data/ligo/full/dataset/meta_o3b_matched.csv` |
| O4a quiet | 1,200 | `data/ligo/full/dataset/meta_o4a.csv` |

## Method and pipeline

```mermaid
flowchart LR
    A[GWOSC H1 strain] --> B[Prepare quiet windows and pictures]
    G[Gravity Spy O1-O3b labels] --> B
    B --> C[Time-separated train, validation, O3 evaluation]
    C --> D[Train autoencoders on quiet training data]
    D --> E[Reconstruction-error scores]
    C --> F[Simple picture and strain-energy baselines]
    E --> H[Compare AUROC and validation-threshold flagged rates]
    F --> H
    H --> I[Post-evaluation drift and simulated injections]
```

The original models, alarm levels, and O3 test results remain frozen. Test data was opened once on 7 December 2026 (`runs/FINAL_TEST_DONE.txt`); later analyses are additional analyses (post-hoc) and do not tune those models.

## Baselines

- **Simple picture score:** mean squared standardized pixel value.
- **Strain energy:** mean squared standardized strain-slice value, aggregated by maximum or top-five mean.

Each learned score is compared with the applicable no-learning baseline on the same evaluation samples.

## Results

Main in-band AUROC and the fraction of main in-band glitches flagged at the frozen validation alarm are shown below. Every value is from `runs/final_test_results.csv`; intervals are the CSV's 95% bootstrap intervals.

| Method | O3a AUROC (95% interval) | O3a flagged | O3b AUROC (95% interval) | O3b flagged |
|---|---:|---:|---:|---:|
| Picture CNN | 0.905 (0.886â€“0.925) | 66.0% | 0.860 (0.836â€“0.883) | 56.8% |
| Simple picture | 0.937 (0.921â€“0.952) | 68.4% | 0.881 (0.859â€“0.901) | 60.0% |
| Strain energy, max | 0.973 (0.961â€“0.982) | 75.9% | 0.879 (0.857â€“0.901) | 64.3% |
| Dense AE, max | 0.968 (0.957â€“0.978) | 82.4% | 0.927 (0.910â€“0.943) | 72.0% |
| Conv1D AE, max | 0.960 (0.945â€“0.973) | 79.1% | 0.924 (0.906â€“0.940) | 67.0% |

Source: `runs/final_test_results.csv` (rows with group `1 main in-band`). Dense and Conv1D rank the main group strongly on O3b compared with the simple picture score; energy is competitive on O3a and lower on O3b. Flagged fractions use each method's own frozen validation alarm.

Existing result pictures:

![Existing simulated compact-binary injection response with file-cluster intervals; SNR-proxy zero-signal rows are plotted at the origin.](runs/realistic_injection_curves.png)

![Earlier synthetic injection response curves.](runs/injection_curves.png)

The existing injection image predates the SNR-proxy axis and baseline-marker refinements in the script. The generated report figures are in `runs/figures/` and report tables are in `runs/report_tables/`. Figures 01–08 and 10 are present. The adaptation source CSVs now exist; rerun `python src\make_report_tables.py` and `python src\make_figures.py` to add the adaptation table and figure 09. The evaluator also generated `runs/figures/adapted_injection.png`. See `docs/figure_status.txt`.

## Additional analyses

- **Quiet-background drift:** on matched O3b quiet samples, dense-max false alarms are 4.14% (95% file-cluster interval 0.78â€“9.14%); on O4a they are 5.92% (2.25â€“11.08%). Strain-energy max is 0.09% (0.00â€“0.26%) on matched O3b and 0.25% (0.00â€“0.67%) on O4a. Source: `runs/o4_quiet_comparison.csv`.
- **O4a reset diagnostic:** dense-max changes from 5.92% frozen-threshold false alarms to 1.25% under the leave-one-source-file-out reset diagnostic (95% interval 0.25â€“2.58%). This diagnostic is in `runs/o4_alarm_reset.csv`.
- **Class-mix drift:** with the O3a class mix, dense-max AUROC is 0.97 (0.96â€“0.98) on O3a and 0.95 (0.94â€“0.96) on O3b; without Scattered_Light it is 0.99 (0.98â€“0.99) and 0.98 (0.97â€“0.99). Source: `runs/drift_analysis_output.txt`.
- **Seed robustness:** dense-max validation main in-band AUROC is 0.961 for the frozen seed, 0.951 for seed 2, and 0.952 for seed 3. Their O4a quiet false-alarm rates are 5.92%, 5.58%, and 5.58%, respectively. Source: `runs/seed_check.csv` (file-cluster intervals are included there). The frozen model remains the reported model.
- **Simulated merger injections:** the Ripple-generated BNS, NSBH, and BBH study compares learned models with strain energy at a proxy amplitude and includes the zero-signal baseline. For BBH dense-max, flagged fractions at proxy SNR 0 and 30 are 3.5% (0â€“9.5%) and 100% (100â€“100%) on matched O3b, and 12% (1â€“26%) and 100% (100â€“100%) on O4a. These are 95% file-cluster intervals from `runs/realistic_injection_results.csv`; the background-file manifest is `runs/realistic_injection_manifest.csv`, and per-injection parameters are in `runs/realistic_injection_params.csv`.

The figures and tables are saved under `runs/figures/` and `runs/report_tables/` after their generation commands complete. Their source CSV filenames are retained in the generated table names and in `docs/RESULTS_SUMMARY.md`.

## Installation

The checked-in source requires Python and the packages listed in `requirements.txt`. The optional simulated CBC injection script has extra packages in `requirements-realistic-injection.txt`. PyTorch installation can vary by platform; use the build appropriate for your operating system and hardware.

**Windows PowerShell**

```powershell
cd D:\LigoProject
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-realistic-injection.txt
```

**Linux or macOS**

```bash
cd LigoProject
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-realistic-injection.txt
```

The fresh-install commands are documented but have not been run on a clean environment. See `docs/TODO.md` for remaining submission tasks.

## How to run

The data arrays and frozen checkpoints are local and ignored by Git, so cloning alone is not sufficient to execute model scoring. Place the prepared dataset and matching frozen checkpoint bundle at the paths documented in `docs/PROJECT_GUIDE.md`.

Rebuild report tables and figures from the saved CSVs, then update the written summary:

```powershell
python src\make_report_tables.py
python src\make_figures.py
python src\make_summary.py
```

`python src\final_eval.py` is a validation-only dry run. Do not pass `--run-test` or `--again`. The end-to-end `run_all.ps1` includes seed training and the additional O4a adaptation workflow; use it only when intentionally reproducing those analyses. The post-hoc adaptation evaluator has completed once; its results are in `runs/adapt_o4a_results.csv` and `runs/adapted_injection_results.csv`. No standalone demo is currently shipped. To rebuild the dataset, follow the preparation notebooks and install `requirements-data-prep.txt`; adapt their Colab/Drive path setup for your environment.

After reviewing the run log and repository status, `commit_and_tag.ps1` creates small commits, pushes the current branch, and creates/pushes the `final` tag. It also preserves or creates `code-freeze-2026-12-11`. The script refuses protected local data/model/cache paths.

## Repository structure

| Path | Contents |
|---|---|
| `src/` | Data helpers, model training and scoring, analysis and report scripts |
| `config/` | Frozen-model and validation-training configurations |
| `data/` | Local prepared arrays and source inputs; excluded from Git |
| `runs/` | Recorded CSVs, plots, logs, and ignored model checkpoints |
| `notebooks/` | Dataset preparation and exploratory records |
| `docs/` | Project guide, decisions, number check, figure status, and results summary |
| `docs/figure_status.txt` | Current generated-figure inventory and missing output reasons |
| `requirements*.txt` | Base, injection, and data-preparation packages |

## Limitations and future work

The current labeled glitch data is from O1â€“O3b; obtaining validated labeled O4 glitch data requires working Gravity Spy database access. Fine tuning on O4 should wait for a clean labeled test set. The injection pilot uses a proxy amplitude, representative ASDs, and five selected background files per period (`runs/realistic_injection_manifest.csv`); a full raw-strain, file-specific-noise pipeline is future work. More seeds and independent source files would improve robustness estimates. Flagged percentages use model-specific alarms, and low-frequency and rare classes have fewer examples than the main group (`runs/final_test_results.csv`). The source-file bootstrap intervals are slightly narrow because pieces within a file are related. A focused literature review is needed before making novelty claims. These are simulated response measurements, not real gravitational-wave detections.

## References and acknowledgements

- Glanzer et al., *Data quality up to the third observing run of Advanced LIGO: Gravity Spy glitch classifications*, [Gravity Spy dataset record](https://zenodo.org/records/5649212), CC BY 4.0.
- Zevin et al., *Gravity Spy: Integrating Advanced LIGO Detector Characterization, Machine Learning, and Citizen Science*, [arXiv:1611.04596](https://arxiv.org/abs/1611.04596).
- Raikman et al., *GWAK: Gravitational-Wave Anomalous Knowledge with Recurrent Autoencoders*, [arXiv:2309.11537](https://arxiv.org/abs/2309.11537). This project is GWAK-style work and is not the GWAK implementation.
- [GWOSC data and acknowledgement guidance](https://gwosc.org/acknowledgement/), CC BY 4.0; [GWAK 2.0 public repository](https://github.com/ML4GW/gwak), MIT licensed.
- External libraries include NumPy, pandas, SciPy, scikit-learn, Matplotlib, PyTorch, JAX, Astropy, Requests, Ripple, GWpy, and GWOSC. Their authors retain their respective rights and licenses.
- **Our work:** preparing the project-specific splits and scoring inputs, implementing the dense/Conv1D/CNN autoencoders and simple baselines, choosing and freezing validation alarms, running the recorded evaluations and analyses, and writing the report tools. We use external data and libraries with attribution; we do not claim to have implemented GWAK.

- **Live Demo:** https://ligo-project-livid.vercel.app/

## Licence

The original project code in this repository is offered under the MIT License, subject to the separate terms of the external datasets and libraries. See [`LICENSE`](LICENSE).


