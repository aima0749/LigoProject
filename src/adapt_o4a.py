"""POST-HOC quiet-only O4a adaptation; split and rules predeclared in docs/decisions.md."""
import copy, time
import numpy as np
import torch
import common as C
import train_dense as D
from adapt_common import o4a_sets, print_split

EPOCHS, PATIENCE, BATCH, LR = 10, 2, 1024, 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def main():
    sets, groups = o4a_sets(); print_split(sets, groups)
    ck = torch.load(C.MODELS / 'dense_173k.pt', map_location=DEVICE, weights_only=False)
    cfg = ck['cfg']
    model = D.build_model(cfg).to(DEVICE); model.load_state_dict(ck['state'])
    trW, _ = sets['adapt-train']; vaW, _ = sets['adapt-val']
    tr = D.to_slices((trW - ck['mu']) / ck['sd']).reshape(-1, D.SL).copy()
    va = D.to_slices((vaW - ck['mu']) / ck['sd'])
    T = torch.from_numpy(tr).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_state, bad, started = float('inf'), None, 0, time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train(); order = torch.randperm(len(T), device=DEVICE); total = 0.
        for i in range(0, len(T), BATCH):
            xb = T[order[i:i+BATCH]]
            loss = (model(xb)-xb).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss.item()) * len(xb)
        train_loss = total / len(T)
        val_loss = float(D.slice_errors(model, va, DEVICE).mean())
        print(f'epoch {epoch:2d} train {train_loss:.6f} validation {val_loss:.6f}')
        if val_loss < best - 1e-7:
            best, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print('adapt-val reconstruction loss did not improve; early stopping')
                break
    model.load_state_dict(best_state)
    target = C.MODELS / 'dense_173k_o4a_adapted.pt'
    target.parent.mkdir(parents=True, exist_ok=True)
    save_cfg = dict(cfg, name='dense_173k_o4a_adapted', adaptation='POST-HOC quiet-only O4a')
    torch.save(dict(state=model.state_dict(), mu=ck['mu'], sd=ck['sd'], cfg=save_cfg,
                    source='dense_173k', best_adapt_val_loss=best,
                    epochs_rule=EPOCHS, patience=PATIENCE, learning_rate=LR,
                    batch_size=BATCH, elapsed_seconds=time.time()-started), target)
    print('saved', target)


if __name__ == '__main__':
    main()
