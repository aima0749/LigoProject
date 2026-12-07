r"""FINAL evaluation of the frozen models (cnn_z64_lr1e-3, dense_173k, conv1d_c16) plus the two references.

    python src\final_eval.py              dry run: VALIDATION only, checks the script and the known numbers
    python src\final_eval.py --run-test   opens the TEST sets ONCE (writes runs\FINAL_TEST_DONE.txt)

Alarm levels = 99th percentile of validation quiet scores, fixed before the test sets are opened.
"""
import argparse, time
import numpy as np, pandas as pd, torch

import common as C
import train_dense as D
from models import CAE

LOCK = C.RUNS / 'FINAL_TEST_DONE.txt'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
FROZEN = dict(cnn='cnn_z64_lr1e-3', dense='dense_173k', conv='conv1d_c16')
TABLE_A = ['cnn', 'simple', 'energy-max', 'dense-max', 'conv-max']
TABLE_B = ['energy-top5', 'dense-top5', 'conv-top5']
GROUPS_CI = ['1 main in-band', '3 low-frequency (below our band)']
rng = np.random.default_rng(0)


def load_frozen():
    ck = {k: torch.load(C.MODELS / f'{v}.pt', weights_only=False) for k, v in FROZEN.items()}
    cnn = CAE(tuple(ck['cnn']['cfg']['channels']), ck['cnn']['cfg']['code']).to(DEV)
    cnn.load_state_dict(ck['cnn']['state']); cnn.eval()
    nets = {}
    for k in ('dense', 'conv'):
        m = D.build_model(ck[k]['cfg']).to(DEV)
        m.load_state_dict(ck[k]['state']); m.eval()
        nets[k] = m
    return ck, cnn, nets


@torch.no_grad()
def cnn_scores(model, Z, bs=256):
    out = []
    for i in range(0, len(Z), bs):
        xb = torch.from_numpy(Z[i:i + bs]).unsqueeze(1).to(DEV)
        out.append((model(xb) - xb).abs().mean(dim=(1, 2, 3)).cpu())
    return torch.cat(out).numpy()


def score_all(X, W, ck, cnn, nets):
    """every score for one set of pieces: X pictures (N,128,128), W strain (N,16384)"""
    out = {}
    Zp = C.standardise(X, ck['cnn']['mu'], ck['cnn']['sd'])
    out['simple'] = C.simple_score(Zp)
    out['cnn'] = cnn_scores(cnn, Zp)
    S = D.to_slices((W - ck['dense']['mu']) / ck['dense']['sd'])
    for k, v in D.combine((S ** 2).mean(2)).items():           # strain energy control: no learning
        out[f'energy-{k}'] = v
    for name, net in nets.items():
        S = D.to_slices((W - ck[name]['mu']) / ck[name]['sd'])
        for k, v in D.combine(D.slice_errors(net, S, DEV)).items():
            out[f'{name}-{k}'] = v
    return out


def boot(qs, gs, thr, n=1000):
    """95% bootstrap intervals (resampling pieces) for AUROC, flagged share of glitches, false-alarm rate"""
    a, f, fa = [], [], []
    for _ in range(n):
        q = qs[rng.integers(0, len(qs), len(qs))]
        g = gs[rng.integers(0, len(gs), len(gs))]
        a.append(C.auc(q, g)); f.append(float((g > thr).mean())); fa.append(float((q > thr).mean()))
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return ci(a), ci(f), ci(fa)


def evaluate(period, M, scores, thr, rows=None):
    C.report(period + ' [pictures, simple, strain energy, dense, conv: max over slices]', M, {n: (scores[n], thr[n]) for n in TABLE_A})
    C.report(period + ' [top-5 combining]', M, {n: (scores[n], thr[n]) for n in TABLE_B})
    if rows is None:
        return
    qm = (M.kind == 'quiet').values
    grp = np.array([C.GROUP.get(l, '4 rare / other') for l in M.label.values])
    for n in TABLE_A + TABLE_B:
        s, t = scores[n], thr[n]
        for g in GROUPS_CI:
            gm = (~qm) & (grp == g)
            if not gm.any():
                continue
            (a_lo, a_hi), (f_lo, f_hi), (r_lo, r_hi) = boot(s[qm], s[gm], t)
            rows.append(dict(period=period, method=n, group=g, n_glitch=int(gm.sum()), n_quiet=int(qm.sum()),
                             far=float((s[qm] > t).mean()), far_lo=r_lo, far_hi=r_hi,
                             auroc=C.auc(s[qm], s[gm]), auroc_lo=a_lo, auroc_hi=a_hi,
                             flagged=float((s[gm] > t).mean()), flagged_lo=f_lo, flagged_hi=f_hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-test', action='store_true', help='open the TEST sets (once)')
    ap.add_argument('--again', action='store_true', help='allow a second test run (record why in docs/decisions.md)')
    args = ap.parse_args()
    commit = C.git_commit()
    print('device:', DEV, '| git commit:', commit)
    if args.run_test:
        if LOCK.exists() and not args.again:
            print('REFUSED: the test sets were already evaluated:\n', LOCK.read_text()); return
        if 'uncommitted' in commit:
            print('REFUSED: commit your code first (git add . ; git commit -m "..."), then run again.'); return

    ck, cnn, nets = load_frozen()

    # ---- alarm levels from VALIDATION quiet pieces; validation glitches only for the dry run table ----
    Xq, Mq = C.load_split('val'); Wq, _ = D.load_w('val')
    Xg, Mg = C.load_split('valg'); Wg, _ = D.load_w('valg')
    sq, sg = score_all(Xq, Wq, ck, cnn, nets), score_all(Xg, Wg, ck, cnn, nets)
    thr = {n: float(np.percentile(sq[n], 99)) for n in sq}
    print('alarm levels (validation 99th percentile):', {n: round(t, 4) for n, t in thr.items()})
    evaluate('VALIDATION', pd.concat([Mq, Mg], ignore_index=True), {n: np.r_[sq[n], sg[n]] for n in sq}, thr)

    if not args.run_test:
        print('\nDry run only: the test sets were NOT opened.')
        return

    rows = []
    for period, split in [('TEST O3a', 'test_o3a'), ('TEST O3b', 'test_o3b')]:
        X, M = C.load_split(split)
        W, M2 = D.load_w(split)
        assert len(M) == len(M2)
        s = score_all(X, W, ck, cnn, nets)
        evaluate(period, M, s, thr, rows)
        np.savez_compressed(C.RUNS / f'final_scores_{split}.npz', **s)
    pd.DataFrame(rows).to_csv(C.RUNS / 'final_test_results.csv', index=False)
    LOCK.write_text(f'test sets evaluated {time.strftime("%Y-%m-%d %H:%M")} at git commit {commit}\n')
    C.append_run_log(dict(name='FINAL_TEST', when=time.strftime('%Y-%m-%d %H:%M'), git_commit=commit, test_peeked=True))
    print('\nsaved runs\\final_test_results.csv and runs\\final_scores_*.npz')


if __name__ == '__main__':
    main()