"""Shared helpers: paths, data loading, the simple score, evaluation tables, run log.
No PyTorch in here, so it can be imported by any script."""
from pathlib import Path
import subprocess
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / 'data' / 'ligo' / 'full' / 'dataset'
RUNS = PROJECT / 'runs'
MODELS = RUNS / 'models'
RUN_LOG = RUNS / 'run_log.csv'

# glitch groups used for the pooled results (decided from the frequency check and the class counts)
GROUP = {}
for c in ['Extremely_Loud', 'Koi_Fish', 'Blip', 'Scattered_Light', 'Blip_Low_Frequency']: GROUP[c] = '1 main in-band'
for c in ['Tomte', 'Repeating_Blips', 'Fast_Scattering']: GROUP[c] = '2 other in-band'
for c in ['Low_Frequency_Burst', 'Low_Frequency_Lines']: GROUP[c] = '3 low-frequency (below our band)'

def load_split(name):
    """pictures (N,128,128) float32 and the table of times/labels for one part of the dataset"""
    X = np.load(DATASET / f'X_{name}.npy').astype(np.float32)
    M = pd.read_csv(DATASET / f'meta_{name}.csv')
    if len(X) > len(M):
        # the Colab build wrote the validation glitch pictures at the END of X_val.npy; the meta file lists only the quiet ones
        print(f'note: X_{name}.npy has {len(X)} pictures but meta has {len(M)} rows; keeping the first {len(M)}')
        X = X[:len(M)]
    assert len(X) == len(M), f'{name}: {len(X)} pictures vs {len(M)} meta rows'
    return X, M


def norm_stats(X_train):
    """per-pixel mean and spread, from TRAINING pictures only"""
    return X_train.mean(0), X_train.std(0) + 1e-6


def standardise(X, mu, sd):
    return ((X - mu) / sd).astype(np.float32)


def simple_score(Z):
    """the non-learning reference score: mean squared z-score of a standardised picture (about 1.0 for a normal one)"""
    return (Z ** 2).mean(axis=(1, 2))


def auc(quiet_scores, glitch_scores):
    y = np.r_[np.zeros(len(quiet_scores)), np.ones(len(glitch_scores))]
    return float(roc_auc_score(y, np.r_[quiet_scores, glitch_scores]))


def report(period, M, methods):
    """Print false alarms and detection per glitch group and class.
    M: table with columns kind ('quiet'/'glitch') and label. methods: {'name': (score per row of M, alarm level)}.
    Returns {'name': {'far': ..., 'main_auc': ...}}"""
    qm = (M.kind == 'quiet').values
    gm = ~qm
    lab = M.label.values
    grp = np.array([GROUP.get(l, '4 rare / other') for l in lab])
    print(f'\n=== {period}: {int(qm.sum())} quiet pieces, {int(gm.sum())} glitch pieces ===')
    print('false alarms:   ' + '   '.join(f'{n} {100 * float((s[qm] > t).mean()):.1f}%' for n, (s, t) in methods.items()))
    out = {}
    main = gm & (grp == '1 main in-band')
    for n, (s, t) in methods.items():
        out[n] = dict(far=float((s[qm] > t).mean()),
                      main_auc=auc(s[qm], s[main]) if main.any() else float('nan'))
    if not gm.any():
        return out

    def line(title, mask):
        cells = ' | '.join(f'{100 * float((s[mask] > t).mean()):10.0f}% {auc(s[qm], s[mask]):9.2f}' for n, (s, t) in methods.items())
        print(f'{title:34s} {int(mask.sum()):4d}  {cells}')

    print(f'{"":34s} {"n":>4s}  ' + ' | '.join(f'{n + " flagged":>11s} {n + " AUROC":>9s}' for n in methods))
    for g_ in sorted(set(grp[gm])):
        line(g_, gm & (grp == g_))
    print('  by class:')
    for l in sorted(set(lab[gm])):
        line('   ' + l, gm & (lab == l))
    return out


def git_commit():
    """short commit hash of the code that produced a run ('+uncommitted-changes' if src/config were edited since)"""
    try:
        c = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=PROJECT, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'src', 'config'], cwd=PROJECT, capture_output=True, text=True, timeout=10).stdout.strip()
        return (c or 'no-commit-yet') + ('+uncommitted-changes' if dirty else '')
    except Exception:
        return 'git-unavailable'


def append_run_log(row):
    """add one row to runs/run_log.csv (new columns are handled, old rows are kept)"""
    RUNS.mkdir(exist_ok=True)
    df = pd.DataFrame([row])
    if RUN_LOG.exists():
        df = pd.concat([pd.read_csv(RUN_LOG), df], ignore_index=True)
    df.to_csv(RUN_LOG, index=False)