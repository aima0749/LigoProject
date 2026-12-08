2026-11-27: stopped CNN tuning. code 16/64 and 3.2M-parameter models all give validation main in-band AUROC 0.88 vs 0.91 simple score; score variants (squared, top-100) did not help.

2026-11-27: stopped CNN tuning. code 16/64 and 3.2M-parameter models all give validation main in-band AUROC 0.88 vs 0.91 simple score; score variants (squared, top-100) did not help.
2026-11-30: stopped dense tuning. 70k to 504k parameters and code 8/16/32 all give validation main in-band AUROC 0.95 to 0.97; differences are within noise for 93 glitches. Final models chosen before any test look: dense_173k and cnn_z64_lr1e-3, plus the simple picture score and the strain energy control.
2026-11-30: tried GWAK-2-style density on the dense_173k latent codes (Gaussian on training codes). Validation main in-band AUROC 0.82 vs 0.96 for reconstruction error. Dropped.

2026-11-30: LSTM autoencoder (52,625 parameters) did not train: loss stuck at about 0.797 (the level of predicting zeros) for 3 epochs at 65 s per epoch. Stopped, not logged.
2026-11-30: GWAK 2.0 repo read (README and training README only): contrastive learning plus flow model, two detectors, O4 MDC data. Full pipeline not run: needs two detectors and a different setup.
2026-11-30: conv1d autoencoder (91,617 parameters) validation main in-band AUROC 0.95/0.96, same as dense; model type does not change detection. Model tuning stopped. Final models: dense_173k, conv1d_c16, cnn_z64_lr1e-3, plus simple picture score and strain energy control.

2026-12-08: post-hoc realistic CBC injection pilot run on 200 quiet pieces across five source files each from matched O3b and O4a. Signals use IMRPhenomD / IMRPhenomD_NRTidalv2, H1 antenna projection, and representative published period ASD curves; no frozen models or validation alarm levels changed. Full raw-file injection was not practical in this Windows environment because GWOSC 4096-second HDF5 transfers were repeatedly interrupted, so results are a representative-ASD whitened-domain response study, not a full raw-strain pipeline or real-GW sensitivity result. See src/inject_realistic.py and runs/realistic_injection_*.
