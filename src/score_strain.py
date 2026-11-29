"""Control: a NON-learning score on the same cleaned strain the dense model sees. Validation only."""
import numpy as np, pandas as pd
import common as C
import train_dense as D

Wtr, _ = D.load_w('train'); Wva, Mva = D.load_w('val'); Wg, Mg = D.load_w('valg')
mu, sd = float(Wtr.mean()), float(Wtr.std())
Sva, Sg = [D.to_slices((w - mu) / sd) for w in (Wva, Wg)]

# energy of every 50 ms slice: mean of squared values (about 1 for normal noise)
Eq, Eg = (Sva ** 2).mean(2), (Sg ** 2).mean(2)
cq, cg = D.combine(Eq), D.combine(Eg)

methods = {}
for k in cq:
    methods['energy-' + k] = (np.r_[cq[k], cg[k]], float(np.percentile(cq[k], 99)))

# the picture-based simple score, for reference
Xtr, _ = C.load_split('train'); Xva, _ = C.load_split('val'); Xg, _ = C.load_split('valg')
pm, ps = C.norm_stats(Xtr)
sq, sg = C.simple_score(C.standardise(Xva, pm, ps)), C.simple_score(C.standardise(Xg, pm, ps))
methods['simple'] = (np.r_[sq, sg], float(np.percentile(sq, 99)))

C.report('validation, strain energy control', pd.concat([Mva, Mg], ignore_index=True), methods)