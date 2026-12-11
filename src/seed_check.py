"""POST-HOC seed robustness: validation sensitivity and quiet O4a/matched-O3b FAR.

Never opens test_o3a or test_o3b. Run after training dense_173k_seed2/3.
"""
import numpy as np
import pandas as pd
import torch
import common as C
import train_dense as D

BOOTSTRAPS, RNG = 2000, np.random.default_rng(20261208)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_net(name):
    ck = torch.load(C.MODELS / f'{name}.pt', map_location=DEVICE, weights_only=False)
    net = D.build_model(ck['cfg']).to(DEVICE)
    net.load_state_dict(ck['state']); net.eval()
    return ck, net


def score(ck, net, W):
    S = D.to_slices((W - ck['mu']) / ck['sd'])
    E = D.slice_errors(net, S, DEVICE)
    return D.combine(E)


def auc(q, g):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.r_[np.zeros(len(q)), np.ones(len(g))], np.r_[q, g]))


def cluster_ci(scores, groups, threshold):
    unique, inv = np.unique(groups, return_inverse=True)
    k = len(unique)
    n = np.bincount(inv, minlength=k)
    f = np.bincount(inv, weights=(scores > threshold).astype(float), minlength=k)
    draws = RNG.integers(0, k, size=(BOOTSTRAPS, k))
    vals = f[draws].sum(1) / n[draws].sum(1)
    return tuple(map(float, np.percentile(vals, [2.5, 97.5]))), k


def load_quiet(split):
    W, M = D.load_w(split)
    q = M.kind.eq('quiet').to_numpy()
    return W[q], M.loc[q].reset_index(drop=True)


def main():
    Wv, Mv = D.load_w('val'); Wg, Mg = D.load_w('valg')
    qv, qg = Mv.kind.eq('quiet').to_numpy(), Mg.kind.eq('quiet').to_numpy()
    main_g = Mg.label.isin([k for k, v in C.GROUP.items() if v == '1 main in-band']).to_numpy()
    rows = []
    for name in ['dense_173k', 'dense_173k_seed2', 'dense_173k_seed3']:
        ck, net = load_net(name)
        v, g = score(ck, net, Wv), score(ck, net, Wg)
        for method in ['max', 'top5']:
            threshold = float(np.percentile(v[method][qv], 99))
            val_auc = auc(v[method][qv], g[method][main_g])
            row = dict(model=name, method=f'dense-{method}', validation_threshold=threshold,
                       validation_main_inband_auroc=val_auc)
            for period, split in [('O4a', 'o4a'), ('O3b_matched', 'o3b_matched')]:
                W, M = load_quiet(split)
                s = score(ck, net, W)[method]
                ids = np.floor(M.gps.to_numpy(float) / 4096).astype(np.int64)
                (lo, hi), nf = cluster_ci(s, ids, threshold)
                row[f'{period}_n'] = len(s); row[f'{period}_source_files'] = nf
                row[f'{period}_far'] = float((s > threshold).mean())
                row[f'{period}_far_ci_low'] = lo; row[f'{period}_far_ci_high'] = hi
            rows.append(row)
    out = pd.DataFrame(rows)
    out.insert(0, 'header', 'POST-HOC seed robustness; validation and quiet-background metrics only; no test_o3a/test_o3b')
    out.to_csv(C.RUNS / 'seed_check.csv', index=False)
    print('POST-HOC seed check; quiet-background file-cluster bootstrap intervals (95%)')
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
