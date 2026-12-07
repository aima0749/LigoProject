r"""POST-HOC whitened-domain injection test (decided after the final test: say so in the report).
Adds simulated signals to copies of QUIET pieces and measures the share flagged vs signal strength.
Alarm levels come from VALIDATION quiet pieces. Nothing here is used to choose models or thresholds.

    python src\inject_test.py
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common as C
import train_dense as D
import final_eval as F

FS, N = 4096, 16384
SNRS = [0, 4, 6, 8, 10, 12, 15, 20, 30]
N_INJ = 400
BOOTSTRAPS = 1000
SIGNALS = ['sg100', 'sg200', 'sg400', 'chirp']
METHODS = ['energy-max', 'dense-max', 'conv-max', 'energy-top5', 'dense-top5', 'conv-top5']
PERIODS = [('O3a', 'O3a'), ('O3b', 'O3b'), ('O4a', 'o4a'), ('O3b matched', 'o3b_matched')]
rng = np.random.default_rng(123)


def chirp(r, f_lo=20.0, f_hi=150.0, mc_msun=20.0):
    """leading-order inspiral chirp (no merger, no ringdown), f_lo -> f_hi"""
    mc = mc_msun * 4.925491e-6                       # chirp mass in seconds
    tau_of = lambda f: (5 / 256) * (np.pi * f) ** (-8 / 3) * mc ** (-5 / 3)
    dur = tau_of(f_lo) - tau_of(f_hi)
    t_start = r.uniform(0.3, N / FS - 0.3 - dur)
    tt = np.arange(N) / FS
    tau = tau_of(f_lo) - (tt - t_start)              # time to coalescence
    m = (tt >= t_start) & (tau > tau_of(f_hi))
    f = np.zeros(N)
    f[m] = (1 / np.pi) * (5 / (256 * tau[m])) ** (3 / 8) * mc ** (-5 / 8)
    phase = 2 * np.pi * np.cumsum(f) / FS + r.uniform(0, 2 * np.pi)
    h = np.zeros(N)
    h[m] = f[m] ** (2 / 3) * np.sin(phase[m])
    k = int(m.sum())
    w = np.ones(k)
    a, b = min(205, k // 2), min(20, k // 4)
    w[:a] = 0.5 * (1 - np.cos(np.pi * np.arange(a) / a))
    w[-b:] *= 0.5 * (1 + np.cos(np.pi * np.arange(b) / b))
    h[m] *= w
    return h, dur


def unit_signal(kind, r):
    """a signal with sum(h^2) = 1, placed at a random time inside the 4 s piece"""
    if kind.startswith('sg'):
        f0 = float(kind[2:])
        t = np.arange(N) / FS - r.uniform(0.6, 3.4)
        tau = 9 / (2 * np.pi * f0)                    # Q = 9
        h = np.exp(-(t / tau) ** 2) * np.sin(2 * np.pi * f0 * t + r.uniform(0, 2 * np.pi))
    else:
        h, _ = chirp(r)
    return h / np.sqrt((h ** 2).sum())


def strain_scores(W, ck, nets):
    out = {}
    S = D.to_slices((W - ck['dense']['mu']) / ck['dense']['sd'])
    for k, v in D.combine((S ** 2).mean(2)).items():          # strain energy control, no learning
        out[f'energy-{k}'] = v
    for name, net in nets.items():
        S = D.to_slices((W - ck[name]['mu']) / ck[name]['sd'])
        for k, v in D.combine(D.slice_errors(net, S, F.DEV)).items():
            out[f'{name}-{k}'] = v
    return out


def load_period(key):
    if key in ('O3a', 'O3b'):
        W, M = D.load_w({'O3a': 'test_o3a', 'O3b': 'test_o3b'}[key])
    else:
        W, M = D.load_w(key)
    keep = (M.kind == 'quiet').to_numpy()
    return W[keep], M.loc[keep].reset_index(drop=True)


def rho50(x, y):
    if y[0] >= 0.5:
        return 0.0
    for i in range(1, len(x)):
        if y[i] >= 0.5:
            return float(x[i - 1] + (0.5 - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))
    return float('nan')


ck, cnn, nets = F.load_frozen()
sigma_w = ck['dense']['sd'] * np.sqrt(2048 / 990)     # per-sample noise level of flat noise over the full band
print('sigma_w:', round(float(sigma_w), 4), '| chirp duration:', round(chirp(rng)[1], 2), 's')

Wv, _ = D.load_w('val')
sv = strain_scores(Wv, ck, nets)
thr = {m: float(np.percentile(sv[m], 99)) for m in METHODS}
print('alarm levels from validation (final_eval printed: energy-max 2.8193, dense-max 0.8843, conv-max 0.8764):')
print({m: round(t, 4) for m, t in thr.items()})

rows = []
for label, key in PERIODS:
    if not (C.DATASET / ('W_' + {'O3a': 'test_o3a', 'O3b': 'test_o3b'}.get(key, key) + '.npy')).exists():
        print('skipping', label, '(file not in the dataset folder yet)'); continue
    Wq, Mq = load_period(key)
    picks = rng.choice(len(Wq), size=min(N_INJ, len(Wq)), replace=False)
    base = Wq[picks]
    gps = Mq.gps.to_numpy()[picks]
    file_groups = np.floor(gps / 4096).astype(np.int64)
    n_files = len(np.unique(file_groups))
    draws = rng.integers(0, n_files, size=(BOOTSTRAPS, n_files))
    _, inverse = np.unique(file_groups, return_inverse=True)
    for sig in SIGNALS:
        H = np.stack([unit_signal(sig, rng) for _ in range(len(base))]).astype(np.float32)
        for snr in SNRS:
            injected = (base + np.float32(snr * sigma_w) * H).astype(np.float32, copy=False)
            sc = strain_scores(injected, ck, nets)
            for m in METHODS:
                flags = sc[m] > thr[m]
                n_by_file = np.bincount(inverse, minlength=n_files)
                f_by_file = np.bincount(inverse, weights=flags.astype(float), minlength=n_files)
                boot = f_by_file[draws].sum(axis=1) / n_by_file[draws].sum(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append(dict(period=label, signal=sig, snr=snr, method=m, n=len(base),
                                 n_source_files=n_files, flagged=float(flags.mean()),
                                 flagged_lo=float(lo), flagged_hi=float(hi)))
    print(label, 'done:', len(base), 'pieces per point across', n_files, 'source files')

R = pd.DataFrame(rows)
R.to_csv(C.RUNS / 'injection_results.csv', index=False)

print('\nfalse alarms with NO injection (snr 0), % of the 400 pieces:')
print((100 * R[(R.snr == 0) & (R.signal == 'sg100')].pivot(index='method', columns='period', values='flagged')).round(1).to_string())

print('\nrho50 = signal strength at which half of the injections are flagged (lower = more sensitive; nan = not reached by 30)')
t = R.groupby(['signal', 'method', 'period']).apply(lambda d: rho50(d.sort_values('snr').snr.values, d.sort_values('snr').flagged.values))
print(t.unstack('period').round(1).to_string())

fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
col = {'energy-max': 'gray', 'dense-max': 'tab:blue', 'conv-max': 'tab:orange'}
ls = {'O3a': '-', 'O3b': '--', 'O4a': ':', 'O3b matched': '-.'}
for ax, sig in zip(axes.ravel(), SIGNALS):
    for (m, p), d in R[(R.signal == sig) & R.method.isin(col)].groupby(['method', 'period']):
        d = d.sort_values('snr')
        ax.plot(d.snr, 100 * d.flagged, color=col[m], ls=ls[p], label=f'{m} {p}')
        ax.fill_between(d.snr, 100 * d.flagged_lo, 100 * d.flagged_hi,
                        color=col[m], alpha=0.08)
    ax.set_title(sig); ax.set_xlabel('signal strength (SNR, approximate)'); ax.grid(alpha=0.3)
axes[0, 0].set_ylabel('% of injections flagged'); axes[1, 0].set_ylabel('% of injections flagged')
axes[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(C.RUNS / 'injection_curves.png', dpi=150)
print('\nsaved runs\\injection_results.csv and runs\\injection_curves.png')
