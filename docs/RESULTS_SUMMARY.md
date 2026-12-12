# Results summary

We prepared quiet H1 data and labeled O3 glitch examples, trained reconstruction-error autoencoders on quiet training data, and compared them with simple picture and strain-energy scores. The frozen O3 test evaluation was opened once; its date is recorded in `runs/FINAL_TEST_DONE.txt`. Later drift, seed, and simulated-injection studies are additional analyses (post-hoc).

## Main O3 results

Main in-band AUROC, saved 95% intervals, and the flagged fraction at the frozen validation alarm. Source: `runs/final_test_results.csv`.

| Method | O3a AUROC (95% interval) | O3a flagged | O3b AUROC (95% interval) | O3b flagged |
|---|---:|---:|---:|---:|
| Picture CNN | 0.905 (0.886–0.925) | 66.0% | 0.860 (0.836–0.883) | 56.8% |
| Simple picture score | 0.937 (0.921–0.952) | 68.4% | 0.881 (0.859–0.901) | 60.0% |
| Strain energy, max | 0.973 (0.961–0.982) | 75.9% | 0.879 (0.857–0.901) | 64.3% |
| Dense AE, max | 0.968 (0.957–0.978) | 82.4% | 0.927 (0.910–0.943) | 72.0% |
| Conv1D AE, max | 0.960 (0.945–0.973) | 79.1% | 0.924 (0.906–0.940) | 67.0% |

The strain-energy baseline leads the listed O3a AUROC; dense and Conv1D score above the simple picture baseline on O3b. Each method uses its own frozen validation alarm. Source: `runs/final_test_results.csv`.

## Quiet-background drift

| Period | Method | FAR (95% file-cluster interval) | CSV |
|---|---|---:|---|
| O3b matched | energy-max | 0.1% (0.0%–0.3%) | `o4_quiet_comparison.csv` |
| O3b matched | dense-max | 4.1% (0.8%–9.1%) | `o4_quiet_comparison.csv` |
| O4a | energy-max | 0.2% (0.0%–0.7%) | `o4_quiet_comparison.csv` |
| O4a | dense-max | 5.9% (2.2%–11.1%) | `o4_quiet_comparison.csv` |

Dense-max O4a FAR changes from 5.9% under the frozen threshold to 1.2% in the leave-one-source-file-out reset diagnostic (0.3%–2.6%). Source: `runs/o4_alarm_reset.csv`.

## Class-mix drift

| Mix | O3a AUROC (95% interval) | O3b AUROC (95% interval) | CSV |
|---|---:|---:|---|
| with scattered light | 0.970 (0.960–0.980) | 0.950 (0.940–0.960) | `class_mix_drift.csv` |
| without scattered light | 0.990 (0.980–0.990) | 0.980 (0.970–0.990) | `class_mix_drift.csv` |
## Seed robustness

| Model | Validation main AUROC | O4a FAR (95% interval) | CSV |
|---|---:|---:|---|
| dense_173k | 0.961 | 5.9% (2.2%–10.9%) | `seed_check.csv` |
| dense_173k_seed2 | 0.951 | 5.6% (2.2%–9.9%) | `seed_check.csv` |
| dense_173k_seed3 | 0.952 | 5.6% (2.2%–9.8%) | `seed_check.csv` |

The frozen dense model remains the reported model. Source: `runs/seed_check.csv`.

## Simulated BBH injection response

| Period | Method | Zero-signal baseline (95% interval) | Proxy SNR 30 (95% interval) | CSV |
|---|---|---:|---:|---|
| O3b matched | dense-max | 3.5% (0.0%–9.5%) | 100.0% (100.0%–100.0%) | `realistic_injection_results.csv` |
| O3b matched | energy-max | 0.5% (0.0%–1.5%) | 78.5% (71.0%–86.0%) | `realistic_injection_results.csv` |
| O4a | dense-max | 12.0% (1.0%–26.0%) | 100.0% (100.0%–100.0%) | `realistic_injection_results.csv` |
| O4a | energy-max | 1.0% (0.0%–3.0%) | 82.5% (74.5%–89.0%) | `realistic_injection_results.csv` |

The zero-signal rows are the baseline. This is a simulated-signal response test using an SNR proxy, not a real-event detection. Background selection is recorded in `runs/realistic_injection_manifest.csv`; sampled injection parameters are in `runs/realistic_injection_params.csv`.

## O4a adaptation

| Model / alarm rule | FAR (95% interval) | CSV |
|---|---:|---|
| frozen / frozen_o3 | 5.4% (2.5%–9.6%) | `adapt_o4a_results.csv` |
| frozen / frozen_reset | 4.6% (1.2%–9.2%) | `adapt_o4a_results.csv` |
| adapted / adapted | 2.9% (0.8%–5.8%) | `adapt_o4a_results.csv` |

The adaptation conclusion must be taken from these recorded comparisons, not inferred from the training loss.

![Existing CBC injection response curves.](../runs/realistic_injection_curves.png)

![Existing simplified injection response curves.](../runs/injection_curves.png)

## Conclusion

The strain autoencoders compare favorably with the simple picture baseline on O3b, while strain energy is competitive on O3a. Dense-max quiet false alarms rise on the later matched-O3b and O4a samples, and resetting the alarm changes that behavior in the saved file-held-out diagnostic. Simulated BBH response is stronger for dense-max than for strain energy at the tested proxy amplitude, read together with its zero-signal baseline. No result claims a real gravitational-wave detection.

## Limitations and future work

- The O4 glitch labels are unavailable here; obtain validated labeled O4 data through Gravity Spy database access.
- Consider O4 fine tuning only with a clean labeled test set kept independent of training and calibration.
- The injection uses an SNR proxy, representative ASDs, and selected background files per period (`realistic_injection_manifest.csv`); build a full raw-strain injection and file-specific noise-estimation pipeline.
- Add more seeds and independent source files. Pieces in the same file are related, so file-cluster intervals are slightly narrow. Flagged percentages use model-specific alarms, and low-frequency/rare groups have smaller samples (`final_test_results.csv`).
- Complete a literature-based novelty check before making novelty claims.
