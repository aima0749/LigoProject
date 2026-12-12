"""POST-HOC quiet-only O4a adaptation evaluation; adapt-test is opened once here."""
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as C
import train_dense as D
import final_eval as F
import inject_realistic as I
from adapt_common import o4a_sets, print_split

BOOTSTRAPS, RNG = 2000, np.random.default_rng(20261208)
DEVICE = F.DEV
SNRS = [0, 10, 15, 20, 30]
FAMILIES = list(I.BANK)


def load_dense(name):
    ck = torch.load(C.MODELS / f'{name}.pt', map_location=DEVICE, weights_only=False)
    model = D.build_model(ck['cfg']).to(DEVICE); model.load_state_dict(ck['state']); model.eval()
    return ck, model


def scores(ck, model, W):
    S = D.to_slices((W - ck['mu']) / ck['sd'])
    E = D.slice_errors(model, S, DEVICE)
    result = {f'dense-{k}': v for k, v in D.combine(E).items()}
    result['energy-max'] = D.combine((S ** 2).mean(2))['max']
    return result


def cluster_ci(s, groups, threshold):
    unique, inv = np.unique(groups, return_inverse=True); k = len(unique)
    n = np.bincount(inv, minlength=k)
    f = np.bincount(inv, weights=(s > threshold).astype(float), minlength=k)
    draw = RNG.integers(0, k, size=(BOOTSTRAPS, k))
    x = f[draw].sum(1) / n[draw].sum(1)
    return tuple(map(float, np.percentile(x, [2.5, 97.5])))


def main_auc(q, g):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.r_[np.zeros(len(q)), np.ones(len(g))], np.r_[q, g]))


def main():
    sets, file_groups = o4a_sets(); print_split(sets, file_groups)
    frozen, fnet = load_dense('dense_173k')
    adapted, anet = load_dense('dense_173k_o4a_adapted')
    # O3 validation alarm levels and sensitivity: validation quiet plus validation glitches only.
    Wv, Mv = D.load_w('val'); Wg, Mg = D.load_w('valg')
    qv, gv = Mv.kind.eq('quiet').to_numpy(), Mg.label.isin(
        [k for k, v in C.GROUP.items() if v == '1 main in-band']).to_numpy()
    frozen_val, adapted_val = scores(frozen, fnet, Wv), scores(adapted, anet, Wv)
    frozen_glitch, adapted_glitch = scores(frozen, fnet, Wg), scores(adapted, anet, Wg)
    sens = {}
    for method in ['dense-max', 'dense-top5']:
        sens[(method, 'frozen')] = main_auc(frozen_val[method][qv], frozen_glitch[method][gv])
        sens[(method, 'adapted')] = main_auc(adapted_val[method][qv], adapted_glitch[method][gv])

    # adapt-val is calibration only; adapt-test quiet pieces are used once below.
    avW, _ = sets['adapt-val']
    frozen_av, adapted_av = scores(frozen, fnet, avW), scores(adapted, anet, avW)
    val_energy = scores(frozen, fnet, Wv)['energy-max']
    thresholds = {
        'frozen_o3': {m: float(np.percentile(frozen_val[m][qv], 99)) for m in ['dense-max','dense-top5']},
        'frozen_reset': {m: float(np.percentile(frozen_av[m], 99)) for m in ['dense-max','dense-top5']},
        'adapted': {m: float(np.percentile(adapted_av[m], 99)) for m in ['dense-max','dense-top5']},
        'energy_o3': {'energy-max': float(np.percentile(val_energy[qv], 99))}}
    Wt, Mt = sets['adapt-test']; groups = Mt.source_file_id.to_numpy()
    frozen_t, adapted_t = scores(frozen, fnet, Wt), scores(adapted, anet, Wt)
    far_rows = []
    for method in ['dense-max', 'dense-top5']:
        for model_name, s, strategy in [('frozen', frozen_t[method], 'frozen_o3'),
                                        ('frozen', frozen_t[method], 'frozen_reset'),
                                        ('adapted', adapted_t[method], 'adapted')]:
            thr = thresholds[strategy][method]; lo, hi = cluster_ci(s, groups, thr)
            far_rows.append(dict(metric='false_alarm', split='adapt-test quiet', method=method,
                model=model_name, alarm_rule=strategy, threshold=thr, n=len(s),
                n_source_files=len(np.unique(groups)), value=float((s > thr).mean()),
                ci_low=lo, ci_high=hi, unit='fraction'))
    s = frozen_t['energy-max']; thr = thresholds['energy_o3']['energy-max']; lo, hi = cluster_ci(s, groups, thr)
    far_rows.append(dict(metric='false_alarm', split='adapt-test quiet', method='energy-max',
        model='energy control', alarm_rule='energy_o3', threshold=thr, n=len(s),
        n_source_files=len(np.unique(groups)), value=float((s > thr).mean()), ci_low=lo,
        ci_high=hi, unit='fraction'))
    for method in ['dense-max', 'dense-top5']:
        for model_name in ['frozen', 'adapted']:
            far_rows.append(dict(metric='validation_main_inband_auroc', split='O3 val+valg',
                method=method, model=model_name, alarm_rule='not applicable', threshold=np.nan,
                n=len(gv), n_source_files=np.nan, value=sens[(method, model_name)],
                ci_low=np.nan, ci_high=np.nan, unit='AUROC'))

    # Realistic waveform response, generated with the shared injection functions.
    # Reuse the same waveform for each SNR and both model variants.
    I.rng = np.random.default_rng(20261208)
    freq, asd, _ = I.load_representative_asd('O4a')
    # Thresholds for frozen+reset and adapted on the same adapt-val pieces.
    inj_thr = {('frozen+reset', m): thresholds['frozen_reset'][m] for m in ['dense-max','dense-top5']}
    inj_thr.update({('adapted', m): thresholds['adapted'][m] for m in ['dense-max','dense-top5']})
    inj_rows = []
    sigma = np.std(Wt, axis=1).astype(np.float32)
    template_rng = np.random.default_rng(20261209)
    for family in FAMILIES:
        H = np.stack([I.waveform_piece(family, float(gps), freq, asd, template_rng)[0]
                      for gps in Mt.gps]).astype(np.float32)
        for snr in SNRS:
            Wi = Wt + (np.float32(snr) * sigma[:, None]) * H
            sf, sa = scores(frozen, fnet, Wi), scores(adapted, anet, Wi)
            for model_name, result in [('frozen+reset', sf), ('adapted', sa)]:
                for method in ['dense-max', 'dense-top5']:
                    flags = result[method] > inj_thr[(model_name, method)]
                    lo, hi = cluster_ci(result[method], groups, inj_thr[(model_name, method)])
                    inj_rows.append(dict(header='POST-HOC; quiet-only O4a; no O4 glitch labels; few test files so intervals are wide',
                        period='O4a adapt-test', waveform=family, snr=snr, method=method,
                        model=model_name, n=len(flags), n_source_files=len(np.unique(groups)),
                        flagged=float(flags.mean()), flagged_ci_low=lo, flagged_ci_high=hi,
                        threshold=inj_thr[(model_name, method)], snr_proxy='unit-norm whitened template x SNR x piece std'))
    inj = pd.DataFrame(inj_rows)
    inj_path = C.RUNS / 'adapted_injection_results.csv'; inj.to_csv(inj_path, index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, family in zip(axes, FAMILIES):
        d = inj[inj.waveform.eq(family)]
        for (model_name, method), g in d.groupby(['model','method']):
            g = g.sort_values('snr')
            ax.plot(g.snr, 100*g.flagged, marker='o', label=f'{model_name} {method}')
            ax.fill_between(g.snr, 100*g.flagged_ci_low, 100*g.flagged_ci_high, alpha=.12)
            z = g[g.snr.eq(0)]
            if len(z): ax.scatter(z.snr, 100*z.flagged, marker='s', facecolors='none', edgecolors='black', zorder=5)
        ax.axvline(0, color='black', ls=':', label='SNR-0 zero-signal baseline')
        ax.set_title(family.replace('_',' ')); ax.set_xlabel('SNR proxy'); ax.grid(alpha=.25)
    axes[0].set_ylabel('Flagged (%)'); axes[0].legend(fontsize=7)
    fig.suptitle('POST-HOC O4a quiet-only injection response; SNR-0 is the zero-signal baseline')
    fig.tight_layout(); plot = C.RUNS / 'figures' / 'adapted_injection.png'; plot.parent.mkdir(exist_ok=True)
    fig.savefig(plot, dpi=200); plt.close(fig)

    # Include FAR, sensitivity and injection values in a single tidy result file.
    for _, r in inj.iterrows():
        far_rows.append(dict(metric='injection_flagged', split=r.period, method=r.method,
            model=r.model, alarm_rule='adapt-val 99th percentile', threshold=r.threshold,
            n=r.n, n_source_files=r.n_source_files, value=r.flagged,
            ci_low=r.flagged_ci_low, ci_high=r.flagged_ci_high,
            waveform=r.waveform, snr=r.snr, snr_proxy=r.snr_proxy,
            unit='fraction; SNR-0 is the zero-signal baseline'))
    results = pd.DataFrame(far_rows)
    results.insert(0, 'header', 'POST-HOC; quiet-only O4a; no O4 glitch labels; few test files so intervals are wide')
    results.to_csv(C.RUNS / 'adapt_o4a_results.csv', index=False)
    print('POST-HOC, quiet-only O4a, no O4 glitch labels, few test files so intervals are wide')
    print(results.to_string(index=False)); print('Saved', C.RUNS/'adapt_o4a_results.csv', inj_path, plot)
    far = results[(results.metric == 'false_alarm') & results.method.isin(['dense-max','dense-top5'])]
    reset = {r.method:r.value for _,r in far[far.alarm_rule.eq('frozen_reset')].iterrows()}
    adapted_far = {r.method:r.value for _,r in far[far.alarm_rule.eq('adapted')].iterrows()}
    auc_drop = any(sens[(m,'frozen')] - sens[(m,'adapted')] > .02 for m in ['dense-max','dense-top5'])
    inj_data = inj[inj.snr.gt(0)]
    response_drop = False
    for _, r in inj_data[inj_data.model.eq('frozen+reset')].iterrows():
        other = inj_data[(inj_data.model.eq('adapted')) & inj_data.waveform.eq(r.waveform) &
                         inj_data.method.eq(r.method) & inj_data.snr.eq(r.snr)]
        if len(other) and r.flagged - float(other.iloc[0].flagged) > .05: response_drop = True
    reset_same = all(abs(reset[m]-adapted_far[m]) <= .01 for m in reset)
    if reset_same: verdict = 'reset is sufficient'
    elif auc_drop or response_drop: verdict = 'trade-off'
    elif all(adapted_far[m] < reset[m] for m in reset): verdict = 'adaptation helps'
    else: verdict = 'trade-off'
    print('VERDICT:', verdict)


if __name__ == '__main__':
    main()

