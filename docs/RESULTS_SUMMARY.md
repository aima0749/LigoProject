# Results summary

This file is populated from saved CSVs by `src/make_summary.py` in runner step S9. Until that step has run, consult the source CSVs listed below; this workspace session could not execute Python because the virtual environment launcher was denied access to its base Python executable.

The project compares frozen O3 anomaly scoring models with simple and strain-energy controls. The O3 results are an audit of the previously evaluated test sets (`final_test_results.csv`). Quiet-background comparisons describe false-alarm drift into matched O3b and O4a (`o4_quiet_comparison.csv`). O4a has no glitch labels, so no O4 glitch sensitivity can be inferred. The realistic waveform work measures simulated amplitude response with an SNR proxy and must be interpreted against the zero-signal rows (`realistic_injection_results.csv`, `realistic_injection_manifest.csv`).

The post-hoc seed check compares the frozen dense model with two new initialization seeds (`seed_check.csv`). The quiet-only adaptation study compares the frozen O3 alarm, a frozen model with a reset alarm, and a separately saved adapted model on held-out O4a quiet files (`adapt_o4a_results.csv`, `adapted_injection_results.csv`). The frozen dense model remains the reported model regardless of these post-hoc findings.

## Limitations

- CNN test values were seen once earlier in Colab. Bootstrap intervals are slightly narrow because pieces from the same source file are related.
- These are post-hoc analyses. Flagged percentages are not directly comparable across models because each uses its own validation alarm threshold.
- Low-frequency and rare glitch groups have small sample counts (`final_test_results.csv`).
- O4 has no glitch labels in this dataset. The O4a labelled-glitch attempt failed and is documented in `docs/decisions.md`; O4 results are quiet-background and simulated-injection results only.
- The injection is simplified: it uses an SNR proxy, representative ASD, a small number of source files per period, and a short analysis window (`realistic_injection_manifest.csv`, `realistic_injection_results.csv`). Always compare signal rows with the SNR-0 zero-signal baseline.
- These results do not claim real gravitational-wave detection. Novelty has not yet been checked through a literature search.

## Conclusion and future work

The frozen models provide anomaly scores on the evaluated O3 data, and the quiet-background comparisons show that score distributions and alarm behavior can change across periods. Alarm resetting and quiet-only adaptation are exploratory operational checks; without O4 glitch labels, they cannot establish O4 glitch sensitivity. The simulated injections are an amplitude-response test, not calibrated astrophysical sensitivity.

Future work: obtain an independently validated labeled O4 set; estimate file-level uncertainty with more source files; predeclare alarm calibration on a representative quiet period; and conduct a focused literature review before making novelty claims.

Run `python src\make_summary.py` after the analysis outputs exist to replace this interim text with CSV-derived values and intervals.
