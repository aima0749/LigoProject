"""GWAK-2-style idea: score slices by how unusual their latent code is (Gaussian density on the embedding).
Uses the trained dense_173k model. Validation only."""
import numpy as np, pandas as pd, torch
import common as C
import train_dense as D

NAME = 'dense_173k'
ck = torch.load(C.MODELS / f'{NAME}.pt', weights_only=False)
cfg, mu, sd = ck['cfg'], ck['mu'], ck['sd']
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model = D.DenseAE(tuple(cfg['hidden']), cfg['code']).to(dev)
model.load_state_dict(ck['state']); model.eval()


@torch.no_grad()
def codes(S):
    flat, out = S.reshape(-1, D.SL), []
    for i in range(0, len(flat), 4096):
        out.append(model.enc(torch.from_numpy(flat[i:i + 4096]).to(dev)).cpu())
    return torch.cat(out).numpy().reshape(S.shape[0], S.shape[1], -1)


Wtr, _ = D.load_w('train'); Wva, Mva = D.load_w('val'); Wg, Mg = D.load_w('valg')
Str, Sva, Sg = [D.to_slices((w - mu) / sd) for w in (Wtr, Wva, Wg)]
del Wtr, Wva, Wg

# fit the Gaussian on TRAINING codes only
Ztr = codes(Str).reshape(-1, cfg['code'])
m = Ztr.mean(0)
Ci = np.linalg.inv(np.cov(Ztr.T) + 1e-6 * np.eye(cfg['code']))


def maha(S):
    d = codes(S) - m
    return np.sqrt(np.einsum('nsi,ij,nsj->ns', d, Ci, d))


lq, lg = D.combine(maha(Sva)), D.combine(maha(Sg))
rq, rg = D.combine(D.slice_errors(model, Sva, dev)), D.combine(D.slice_errors(model, Sg, dev))

methods = {}
for k in lq:
    methods['latent-' + k] = (np.r_[lq[k], lg[k]], float(np.percentile(lq[k], 99)))
    methods['recon-' + k] = (np.r_[rq[k], rg[k]], float(np.percentile(rq[k], 99)))
C.report('validation, latent density vs reconstruction', pd.concat([Mva, Mg], ignore_index=True), methods)