r"""Train the CNN autoencoder from a config file and log the run.

    python src\train_cnn.py config\cnn_z64_lr1e-3.json
    python src\train_cnn.py config\cnn_z64_lr1e-3.json --eval-test     (final models only, once)
"""
import argparse, copy, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch

import common as C
from models import CAE


@torch.no_grad()
def cnn_scores(model, Z, dev, bs=256):
    """one score per picture: mean absolute reconstruction error"""
    model.eval()
    out = []
    for i in range(0, len(Z), bs):
        xb = torch.from_numpy(Z[i:i + bs]).unsqueeze(1).to(dev)
        out.append((model(xb) - xb).abs().mean(dim=(1, 2, 3)).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--eval-test', action='store_true',
                    help='look at the test sets. Use ONLY for the final model, once. The run log records that you did.')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    name, ch, code = cfg['name'], tuple(cfg['channels']), cfg['code']
    lr, batch, epochs, patience, seed = cfg['lr'], cfg['batch'], cfg['epochs'], cfg['patience'], cfg['seed']

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev, '|', torch.cuda.get_device_name(0) if dev == 'cuda' else 'NO GPU - this will be slow')
    torch.manual_seed(seed); np.random.seed(seed)

    # ---- data: statistics from TRAINING pictures only ----
    Xtr, _ = C.load_split('train')
    Xva, Mva = C.load_split('val')
    mu, sd = C.norm_stats(Xtr)
    Ztr, Zva = C.standardise(Xtr, mu, sd), C.standardise(Xva, mu, sd)
    del Xtr, Xva
    Ttr = torch.from_numpy(Ztr).unsqueeze(1).to(dev)

    model = CAE(ch, code).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print('parameters:', n_params)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # ---- training: stops on VALIDATION loss, never on test ----
    best, best_state, bad, hist = 1e9, None, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Ttr), device=dev)
        tot = 0.0
        for i in range(0, len(Ttr), batch):
            xb = Ttr[perm[i:i + batch]]
            loss = (model(xb) - xb).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        tr_loss, va_loss = tot / len(Ttr), float(cnn_scores(model, Zva, dev).mean())
        hist.append((ep, tr_loss, va_loss))
        print(f'epoch {ep:2d}  train {tr_loss:.4f}  validation {va_loss:.4f}  ({time.time() - t0:.0f}s)')
        if va_loss < best - 1e-5:
            best, best_state, bad = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                print('validation stopped improving - stopping early')
                break
    model.load_state_dict(best_state)
    train_seconds = time.time() - t0

    # ---- save model, config and history next to each other ----
    commit = C.git_commit()
    C.MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, cfg=cfg), C.MODELS / f'{name}.pt')
    (C.MODELS / f'{name}.json').write_text(json.dumps(dict(cfg, git_commit=commit), indent=1))
    pd.DataFrame(hist, columns=['epoch', 'train_loss', 'val_loss']).to_csv(C.MODELS / f'{name}_history.csv', index=False)
    print('best validation loss', round(best, 4), '| saved to', C.MODELS / f'{name}.pt')

    # ---- alarm level: 99th percentile of VALIDATION quiet scores ----
    s_va, ss_va = cnn_scores(model, Zva, dev), C.simple_score(Zva)
    s_tr = cnn_scores(model, Ztr, dev)
    thr, thr_s = float(np.percentile(s_va, 99)), float(np.percentile(ss_va, 99))
    print('median error: train', round(float(np.median(s_tr)), 4), ' validation', round(float(np.median(s_va)), 4),
          '(train far below validation = overfitting)')
    print('error of always predicting the mean picture (validation):', round(float(np.abs(Zva).mean()), 4))

    row = dict(name=name, when=time.strftime('%Y-%m-%d %H:%M'), git_commit=commit, config_file=Path(args.config).name,
               channels=str(ch), code=code, lr=lr, batch=batch, seed=seed, params=n_params, device=dev,
               epochs_run=len(hist), best_val_loss=round(best, 4), train_seconds=round(train_seconds),
               test_peeked=bool(args.eval_test))

    # ---- validation glitches (the tuning signal), if they have been built ----
    if (C.DATASET / 'X_valg.npy').exists():
        Xg, Mg = C.load_split('valg')
        Zg = C.standardise(Xg, mu, sd)
        M_all = pd.concat([Mva, Mg], ignore_index=True)
        s_all, ss_all = np.r_[s_va, cnn_scores(model, Zg, dev)], np.r_[ss_va, C.simple_score(Zg)]
        r = C.report('validation (quiet + validation glitches)', M_all, {'cnn': (s_all, thr), 'simple': (ss_all, thr_s)})
        row.update(valg_main_auc_cnn=r['cnn']['main_auc'], valg_main_auc_simple=r['simple']['main_auc'])
    else:
        print('\n(no validation glitches built yet, so only the reconstruction loss is available for tuning)')

    # ---- test sets: only on request, and the log records it ----
    if args.eval_test:
        for per, split in [('O3a', 'test_o3a'), ('O3b', 'test_o3b')]:
            X, M = C.load_split(split)
            Z = C.standardise(X, mu, sd)
            r = C.report(f'TEST {per}', M, {'cnn': (cnn_scores(model, Z, dev), thr), 'simple': (C.simple_score(Z), thr_s)})
            row.update({f'test_{per}_far_cnn': r['cnn']['far'], f'test_{per}_far_simple': r['simple']['far'],
                        f'test_{per}_main_auc_cnn': r['cnn']['main_auc'], f'test_{per}_main_auc_simple': r['simple']['main_auc']})

    C.append_run_log(row)
    print('\nrun logged in', C.RUN_LOG)


if __name__ == '__main__':
    main()