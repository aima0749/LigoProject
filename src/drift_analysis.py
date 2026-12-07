"""POST-HOC drift analysis (decided after seeing the test results: say so in the report).
Uses only the saved test scores and meta tables. No models, no new data."""
import numpy as np, pandas as pd
import common as C

METHODS = ['cnn', 'simple', 'energy-max', 'dense-max', 'conv-max']
MAIN = ['Extremely_Loud', 'Koi_Fish', 'Blip', 'Scattered_Light', 'Blip_Low_Frequency']
# alarm levels fixed on VALIDATION (printed by final_eval.py)
THR = {'simple': 1.0807, 'cnn': 0.7878, 'energy-max': 2.8193, 'dense-max': 0.8843, 'conv-max': 0.8764}
rng = np.random.default_rng(0)

data = {}
for p, split in [('O3a', 'test_o3a'), ('O3b', 'test_o3b')]:
    s = np.load(C.RUNS / f'final_scores_{split}.npz')
    data[p] = ({k: s[k] for k in s.files}, pd.read_csv(C.DATASET / f'meta_{split}.csv'))

counts = data['O3a'][1].query("kind == 'glitch'").label.value_counts()   # common class mix = O3a's


def adjusted(s, M, classes, boot=False):
    """mean of per-class AUROCs, weighted by the O3a class mix"""
    w = np.array([counts.get(c, 0) for c in classes], float); w /= w.sum()
    q = s[(M.kind == 'quiet').values]
    if boot: q = q[rng.integers(0, len(q), len(q))]
    a = []
    for c in classes:
        g = s[((M.kind == 'glitch') & (M.label == c)).values]
        if boot: g = g[rng.integers(0, len(g), len(g))]
        a.append(C.auc(q, g))
    return float(np.dot(w, a))


def with_ci(s, M, classes, n=300):
    b = [adjusted(s, M, classes, True) for _ in range(n)]
    return adjusted(s, M, classes), np.percentile(b, 2.5), np.percentile(b, 97.5)


for title, classes in [('ALL 5 MAIN CLASSES, O3a class mix', MAIN),
                       ('WITHOUT Scattered_Light, O3a class mix', [c for c in MAIN if c != 'Scattered_Light'])]:
    print(f'\n=== class-adjusted AUROC: {title} ===')
    print(f'{"method":12s} {"O3a":>20s} {"O3b":>20s}')
    for m in METHODS:
        cells = []
        for p in ('O3a', 'O3b'):
            a, lo, hi = with_ci(data[p][0][m], data[p][1], classes)
            cells.append(f'{a:.2f} ({lo:.2f}-{hi:.2f})')
        print(f'{m:12s} {cells[0]:>20s} {cells[1]:>20s}')


def recal(s, M, n_cal=300, reps=50):
    qm = (M.kind == 'quiet').values
    q, g = s[qm], s[((M.kind == 'glitch') & M.label.isin(MAIN)).values]
    fa, fl = [], []
    for _ in range(reps):
        perm = rng.permutation(len(q))
        t = np.percentile(q[perm[:n_cal]], 99)
        fa.append(float((q[perm[n_cal:]] > t).mean())); fl.append(float((g > t).mean()))
    return 100 * np.mean(fa), 100 * np.mean(fl)


print('\n=== alarm level from VALIDATION vs reset on 300 new-period quiet pieces (main in-band glitches) ===')
print('(reset: false alarms measured on the remaining quiet pieces, mean of 50 random draws; the 99th percentile of 300 pieces is noisy)')
print(f'{"method":12s} {"period":6s} {"FA% valid.":>10s} {"flagged%":>9s} | {"FA% reset":>9s} {"flagged%":>9s}')
for m in METHODS:
    for p in ('O3a', 'O3b'):
        s, M = data[p]
        qm = (M.kind == 'quiet').values
        gm = ((M.kind == 'glitch') & M.label.isin(MAIN)).values
        fa0, fl0 = 100 * (s[m][qm] > THR[m]).mean(), 100 * (s[m][gm] > THR[m]).mean()
        fa1, fl1 = recal(s[m], M)
        print(f'{m:12s} {p:6s} {fa0:10.1f} {fl0:9.0f} | {fa1:9.1f} {fl1:9.0f}')