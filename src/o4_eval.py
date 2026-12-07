r"""POST-HOC quiet-background comparison for O4a and matched O3b.

Scores the frozen models on quiet pieces only and applies the alarm levels
measured on validation quiet pieces. No O4 glitch labels are available.

    python src\o4_eval.py
"""
import numpy as np
import pandas as pd

import common as C
import train_dense as D
import final_eval as F

METHODS = ["cnn", "simple", "energy-max", "energy-top5", "dense-max",
           "dense-top5", "conv-max", "conv-top5"]
SPLITS = [("O3b screened", "test_o3b"),
          ("O3b matched", "o3b_matched"),
          ("O4a", "o4a")]
BOOTSTRAPS = 2000
rng = np.random.default_rng(20261208)


def quiet_rows(split):
    X, M = C.load_split(split)
    W, M_w = D.load_w(split)
    assert len(M) == len(M_w), f"{split}: picture/strain metadata mismatch"
    quiet = (M.kind == "quiet").to_numpy()
    return X[quiet], W[quiet], M.loc[quiet].reset_index(drop=True)


def interval(values):
    return np.percentile(values, [2.5, 97.5])


def gps_file_groups(meta):
    """Approximate original 4096-second GWOSC file IDs from piece GPS times."""
    return np.floor(meta.gps.to_numpy(dtype=float) / 4096).astype(np.int64)


def cluster_bootstrap(scores, groups, threshold):
    """Resample source files, keeping all sampled pieces from each file together."""
    unique, inverse = np.unique(groups, return_inverse=True)
    k = len(unique)
    flags = (scores > threshold).astype(float)
    n_by_file = np.bincount(inverse, minlength=k)
    f_by_file = np.bincount(inverse, weights=flags, minlength=k)
    draws = rng.integers(0, k, size=(BOOTSTRAPS, k))
    far = f_by_file[draws].sum(axis=1) / n_by_file[draws].sum(axis=1)

    medians = np.empty(BOOTSTRAPS)
    indices = [np.flatnonzero(inverse == j) for j in range(k)]
    for b, selected in enumerate(draws):
        sample = np.concatenate([scores[indices[j]] for j in selected])
        medians[b] = np.median(sample)
    return interval(far), interval(medians), k


def leave_one_file_out_reset(scores, groups):
    """Post-hoc quiet-only threshold check; each file is evaluated out of fold."""
    files = np.unique(groups)
    file_flags, learned_thresholds = [], []
    for file_id in files:
        calibration = groups != file_id
        held_out = groups == file_id
        threshold = float(np.percentile(scores[calibration], 99))
        file_flags.append(float((scores[held_out] > threshold).mean()))
        learned_thresholds.append(threshold)
    file_flags = np.asarray(file_flags)
    draws = rng.integers(0, len(files), size=(BOOTSTRAPS, len(files)))
    lo, hi = interval(file_flags[draws].mean(axis=1))
    return dict(reset_far=float(file_flags.mean()), reset_far_ci_low=float(lo),
                reset_far_ci_high=float(hi),
                reset_threshold_median=float(np.median(learned_thresholds)),
                reset_threshold_min=float(np.min(learned_thresholds)),
                reset_threshold_max=float(np.max(learned_thresholds)),
                n_source_files=len(files))


def main():
    ck, cnn, nets = F.load_frozen()
    Xv, Mv = C.load_split("val")
    Wv, _ = D.load_w("val")
    v = F.score_all(Xv, Wv, ck, cnn, nets)
    thresholds = {name: float(np.percentile(v[name], 99)) for name in METHODS}
    print("Validation quiet 99th percentile thresholds:")
    print({name: round(thresholds[name], 4) for name in METHODS})

    rows = []
    o4_reset_rows = []
    for label, split in SPLITS:
        X, W, M = quiet_rows(split)
        scores = F.score_all(X, W, ck, cnn, nets)
        groups = gps_file_groups(M)
        print(f"\n{label}: {len(M)} quiet pieces")
        for name in METHODS:
            s = scores[name]
            (lo, hi), (med_lo, med_hi), n_files = cluster_bootstrap(
                s, groups, thresholds[name])
            far = float((s > thresholds[name]).mean())
            median = float(np.median(s))
            rows.append(dict(period=label, split=split, method=name, n=len(s),
                             n_source_files=n_files,
                             threshold=thresholds[name], false_alarm_rate=far,
                             far_ci_low=float(lo), far_ci_high=float(hi),
                             median_score=median, median_ci_low=float(med_lo),
                             median_ci_high=float(med_hi)))
            print(f"  {name:12s} FAR={100*far:5.1f}% "
                  f"(95% file-cluster interval {100*lo:.1f}-{100*hi:.1f}%), "
                  f"median={median:.4f} ({med_lo:.4f}-{med_hi:.4f}), "
                  f"{n_files} source files")
            if label == "O4a":
                reset = leave_one_file_out_reset(s, groups)
                o4_reset_rows.append(dict(period=label, method=name,
                                          frozen_threshold=thresholds[name],
                                          frozen_far=far, **reset))

    result = pd.DataFrame(rows)
    result.to_csv(C.RUNS / "o4_quiet_comparison.csv", index=False)
    reset_result = pd.DataFrame(o4_reset_rows)
    reset_result.to_csv(C.RUNS / "o4_alarm_reset.csv", index=False)
    print("\nO4a post-hoc threshold reset (each file held out from calibration):")
    for row in o4_reset_rows:
        print(f"  {row['method']:12s} frozen FAR={100*row['frozen_far']:.1f}% -> "
              f"held-out FAR={100*row['reset_far']:.1f}% "
              f"(95% file bootstrap {100*row['reset_far_ci_low']:.1f}-"
              f"{100*row['reset_far_ci_high']:.1f}%), "
              f"reset threshold median={row['reset_threshold_median']:.4f}")
    print("\nSaved runs\\o4_quiet_comparison.csv")
    print("Saved runs\\o4_alarm_reset.csv")
    print("Intervals resample approximate 4096-second source files (GPS-derived IDs).")
    print("No O4 glitch detection metric is calculated: O4 labels are unavailable.")


if __name__ == "__main__":
    main()
