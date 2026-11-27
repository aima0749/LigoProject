"""Try other scores on the already-trained CNN. Validation only."""
import numpy as np, torch
import common as C
from models import CAE

NAME = 'cnn_z64_lr1e-3'
ck = torch.load(C.MODELS / f'{NAME}.pt', weights_only=False)
cfg, mu, sd = ck['cfg'], ck['mu'], ck['sd']
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model = CAE(tuple(cfg['channels']), cfg['code']).to(dev)
model.load_state_dict(ck['state']); model.eval()

@torch.no_grad()
def scores(Z):
    a, s, t = [], [], []
    for i in range(0, len(Z), 256):
        xb = torch.from_numpy(Z[i:i + 256]).unsqueeze(1).to(dev)
        e = (model(xb) - xb).flatten(1)
        a.append(e.abs().mean(1).cpu())                    # mean absolute (current)
        s.append((e ** 2).mean(1).cpu())                   # mean squared
        t.append(e.abs().topk(100, dim=1).values.mean(1).cpu())  # mean of the 100 worst pixels
    return [torch.cat(x).numpy() for x in (a, s, t)]

Xq, Mq = C.load_split('val')
Xg, Mg = C.load_split('valg')
Zq, Zg = C.standardise(Xq, mu, sd), C.standardise(Xg, mu, sd)
qa, qs, qt = scores(Zq)
ga, gs, gt = scores(Zg)
simple_q, simple_g = C.simple_score(Zq), C.simple_score(Zg)

def thr(q):
    return float(np.percentile(q, 99))

M = __import__('pandas').concat([Mq, Mg], ignore_index=True)
C.report('validation, score variants', M, {
    'abs': (np.r_[qa, ga], thr(qa)),
    'sq': (np.r_[qs, gs], thr(qs)),
    'top100': (np.r_[qt, gt], thr(qt)),
    'simple': (np.r_[simple_q, simple_g], thr(simple_q)),
})