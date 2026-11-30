r"""GWAK-style autoencoders on 200-sample slices of the cleaned strain (H1 only).

    python src\train_dense.py config\dense_173k.json

The config's "model" key picks the network: "dense" (default), "conv" or "lstm".
Validation only: this script never opens the test sets.
"""
import argparse, copy, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

import common as C

SL = 200  # slice length: 200 samples = 50 ms at 4096 Hz


def load_w(name):
    """cleaned strain (N,16384) float32 and its meta table; drops leaked glitch rows at the end, as load_split does"""
    W = np.load(C.DATASET / f'W_{name}.npy', mmap_mode='r')
    M = pd.read_csv(C.DATASET / f'meta_{name}.csv')
    if len(W) > len(M):
        print(f'note: W_{name}.npy has {len(W)} rows but meta has {len(M)}; keeping the first {len(M)}')
    W = np.asarray(W[:len(M)], dtype=np.float32)
    assert len(W) == len(M), f'{name}: {len(W)} strain rows vs {len(M)} meta rows'
    return W, M


def to_slices(W):
    """(N,16384) -> (N,81,200): non-overlapping slices, the last 184 samples are dropped"""
    n = W.shape[1] // SL
    return W[:, :n * SL].reshape(len(W), n, SL)


class DenseAE(nn.Module):
    def __init__(self, hidden=(128, 64), code=16):
        super().__init__()
        dims = [SL, *hidden, code]
        enc, dec = [], []
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        rd = dims[::-1]
        for a, b in zip(rd[:-1], rd[1:]):
            dec += [nn.Linear(a, b), nn.ReLU()]
        self.enc, self.dec = nn.Sequential(*enc[:-1]), nn.Sequential(*dec[:-1])  # no ReLU on code or output

    def forward(self, x):
        return self.dec(self.enc(x))


class Conv1dAE(nn.Module):
    """1D convolutional autoencoder on a 200-sample slice (about 92,000 parameters)"""
    def __init__(self, code=16):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 16, 7, 2, 3), nn.ReLU(),     # 200 -> 100
            nn.Conv1d(16, 32, 7, 2, 3), nn.ReLU(),    # 100 -> 50
            nn.Conv1d(32, 64, 7, 2, 3), nn.ReLU())    # 50 -> 25
        self.fc1 = nn.Linear(64 * 25, code)
        self.fc2 = nn.Linear(code, 64 * 25)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(64, 32, 8, 2, 3), nn.ReLU(),   # 25 -> 50
            nn.ConvTranspose1d(32, 16, 8, 2, 3), nn.ReLU(),   # 50 -> 100
            nn.ConvTranspose1d(16, 1, 8, 2, 3))               # 100 -> 200

    def forward(self, x):                       # x: (B, 200)
        h = self.enc(x.unsqueeze(1)).flatten(1)
        z = self.fc1(h)
        y = self.dec(self.fc2(z).view(-1, 64, 25))
        return y.squeeze(1)


class LSTMAE(nn.Module):
    """recurrent autoencoder: an LSTM reads the 200 samples, the last state is squeezed to `code` numbers,
    a second LSTM rebuilds the 200 samples from that code. (Did not train in our first try: loss stuck near 0.797.)"""
    def __init__(self, hidden=64, code=16):
        super().__init__()
        self.enc = nn.LSTM(1, hidden, batch_first=True)
        self.to_code = nn.Linear(hidden, code)
        self.from_code = nn.Linear(code, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):                      # x: (B, 200)
        _, (h, _) = self.enc(x.unsqueeze(-1))
        z = self.to_code(h[-1])
        d = self.from_code(z).unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(d)
        return self.out(y).squeeze(-1)


def build_model(cfg):
    kind = cfg.get('model', 'dense')
    if kind == 'lstm':
        return LSTMAE(cfg['lstm_hidden'], cfg['code'])
    if kind == 'conv':
        return Conv1dAE(cfg['code'])
    return DenseAE(tuple(cfg['hidden']), cfg['code'])


@torch.no_grad()
def slice_errors(model, S, dev, bs=4096):
    """mean absolute error of every slice: (N,81,200) -> (N,81)"""
    model.eval()
    flat, out = S.reshape(-1, SL), []
    for i in range(0, len(flat), bs):
        xb = torch.from_numpy(flat[i:i + bs]).to(dev)
        out.append((model(xb) - xb).abs().mean(1).cpu())
    return torch.cat(out).numpy().reshape(S.shape[0], S.shape[1])


def combine(E):
    """one score per piece from its slice errors"""
    return {'max': E.max(1), 'top5': np.sort(E, 1)[:, -5:].mean(1)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('config'); args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    name, hidden, code = cfg['name'], tuple(cfg['hidden']), cfg['code']
    lr, batch, epochs, patience, seed = cfg['lr'], cfg['batch'], cfg['epochs'], cfg['patience'], cfg['seed']
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev, '|', torch.cuda.get_device_name(0) if dev == 'cuda' else 'NO GPU - this will be slow')
    torch.manual_seed(seed); np.random.seed(seed)

    # ---- data: scale from TRAINING strain only ----
    Wtr, _ = load_w('train'); Wva, Mva = load_w('val'); Wg, Mg = load_w('valg')
    mu, sd = float(Wtr.mean()), float(Wtr.std())
    print(f'training strain: mean {mu:.4f}  std {sd:.4f}')
    Str, Sva, Sg = [to_slices((w - mu) / sd) for w in (Wtr, Wva, Wg)]
    del Wtr, Wva, Wg
    Ttr = torch.from_numpy(np.ascontiguousarray(Str.reshape(-1, SL))).to(dev)
    print('training slices:', len(Ttr))

    model = build_model(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print('model:', cfg.get('model', 'dense'), '| parameters:', n_params)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best, best_state, bad, hist, t0 = 1e9, None, 0, [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Ttr), device=dev)
        tot = 0.0
        for i in range(0, len(Ttr), batch):
            xb = Ttr[perm[i:i + batch]]
            loss = (model(xb) - xb).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        tr_loss, va_loss = tot / len(Ttr), float(slice_errors(model, Sva, dev).mean())
        hist.append((ep, tr_loss, va_loss))
        print(f'epoch {ep:2d}  train {tr_loss:.4f}  validation {va_loss:.4f}  ({time.time() - t0:.0f}s)')
        if va_loss < best - 1e-5:
            best, best_state, bad = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                print('validation stopped improving - stopping early'); break
    model.load_state_dict(best_state)
    train_seconds = time.time() - t0

    commit = C.git_commit()
    C.MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, cfg=cfg), C.MODELS / f'{name}.pt')
    pd.DataFrame(hist, columns=['epoch', 'train_loss', 'val_loss']).to_csv(C.MODELS / f'{name}_history.csv', index=False)
    print('best validation loss', round(best, 4), '| saved to', C.MODELS / f'{name}.pt')

    # ---- alarm levels: 99th percentile of VALIDATION quiet scores, one per way of combining ----
    cq, cg = combine(slice_errors(model, Sva, dev)), combine(slice_errors(model, Sg, dev))
    methods = {}
    for k in cq:
        methods['dense-' + k] = (np.r_[cq[k], cg[k]], float(np.percentile(cq[k], 99)))
    # the simple per-picture score, for the same pieces, so everything is in one table
    Xtr, _ = C.load_split('train'); Xva, _ = C.load_split('val'); Xg, _ = C.load_split('valg')
    pm, ps = C.norm_stats(Xtr)
    sq, sg = C.simple_score(C.standardise(Xva, pm, ps)), C.simple_score(C.standardise(Xg, pm, ps))
    methods['simple'] = (np.r_[sq, sg], float(np.percentile(sq, 99)))

    M_all = pd.concat([Mva, Mg], ignore_index=True)
    r = C.report('validation (quiet + validation glitches)', M_all, methods)

    row = dict(name=name, when=time.strftime('%Y-%m-%d %H:%M'), git_commit=commit, config_file=Path(args.config).name,
               model=cfg.get('model', 'dense'), hidden=str(hidden), code=code, lr=lr, batch=batch, seed=seed,
               params=n_params, device=dev, epochs_run=len(hist), best_val_loss=round(best, 4),
               train_seconds=round(train_seconds), test_peeked=False)
    for k in ('dense-max', 'dense-top5'):
        row['valg_main_auc_' + k.replace('-', '_')] = r[k]['main_auc']
    C.append_run_log(row)
    print('\nrun logged in', C.RUN_LOG)


if __name__ == '__main__':
    main()