"""Shared, deterministic file-level split for the POST-HOC quiet-only O4a study."""
import numpy as np
import pandas as pd
import common as C
import train_dense as D


def o4a_sets():
    W, M = D.load_w('o4a')
    quiet = M.kind.eq('quiet').to_numpy()
    W, M = W[quiet], M.loc[quiet].reset_index(drop=True)
    M = M.copy()
    M['source_file_id'] = (np.floor(M.gps.to_numpy(float) / 4096).astype(np.int64) * 4096)
    files = np.sort(M.source_file_id.unique())
    n = len(files)
    cut60, cut80 = int(np.ceil(.60*n)), int(np.ceil(.80*n))
    groups = {'adapt-train': files[:cut60], 'adapt-val': files[cut60:cut80],
              'adapt-test': files[cut80:]}
    out = {}
    for name, ids in groups.items():
        mask = M.source_file_id.isin(ids).to_numpy()
        out[name] = (W[mask], M.loc[mask].reset_index(drop=True))
    return out, groups


def print_split(sets, groups):
    for name in ['adapt-train', 'adapt-val', 'adapt-test']:
        W, M = sets[name]
        print(f'{name}: files={groups[name].tolist()} | pieces={len(M)}')
