"""Generate docs/RESULTS_SUMMARY.md from the saved run CSVs, without scoring data."""
from pathlib import Path
import pandas as pd
import common as C


def read(name):
    p=C.RUNS/name
    return pd.read_csv(p) if p.exists() else None


def auc(x): return f'{float(x):.3f}'
def pct(x): return f'{100*float(x):.1f}%'


def main():
    lines=['# Results summary','',
      'We prepared quiet H1 data and labeled O3 glitch examples, trained reconstruction-error autoencoders on quiet training data, and compared them with simple picture and strain-energy scores. The frozen O3 test evaluation was opened once; its date is recorded in `runs/FINAL_TEST_DONE.txt`. Later drift, seed, and simulated-injection studies are additional analyses (post-hoc).','']
    final=read('final_test_results.csv')
    if final is not None:
        rows=final[final.group.eq('1 main in-band')]
        lines+=['## Main O3 results','', 'Main in-band AUROC, saved 95% intervals, and the flagged fraction at the frozen validation alarm. Source: `runs/final_test_results.csv`.','',
          '| Method | O3a AUROC (95% interval) | O3a flagged | O3b AUROC (95% interval) | O3b flagged |','|---|---:|---:|---:|---:|']
        methods=['cnn','simple','energy-max','dense-max','conv-max']
        names={'cnn':'Picture CNN','simple':'Simple picture score','energy-max':'Strain energy, max','dense-max':'Dense AE, max','conv-max':'Conv1D AE, max'}
        for m in methods:
            pair={r.period:r for _,r in rows[rows.method.eq(m)].iterrows()}
            if 'TEST O3a' not in pair or 'TEST O3b' not in pair: continue
            a,b=pair['TEST O3a'],pair['TEST O3b']
            lines.append(f"| {names[m]} | {auc(a.auroc)} ({auc(a.auroc_lo)}–{auc(a.auroc_hi)}) | {pct(a.flagged)} | {auc(b.auroc)} ({auc(b.auroc_lo)}–{auc(b.auroc_hi)}) | {pct(b.flagged)} |")
        lines+=['','The strain-energy baseline leads the listed O3a AUROC; dense and Conv1D score above the simple picture baseline on O3b. Each method uses its own frozen validation alarm. Source: `runs/final_test_results.csv`.','']

    quiet=read('o4_quiet_comparison.csv')
    if quiet is not None:
        rows=quiet[quiet.method.isin(['dense-max','energy-max']) & quiet.period.isin(['O3b matched','O4a'])]
        lines+=['## Quiet-background drift','', '| Period | Method | FAR (95% file-cluster interval) | CSV |','|---|---|---:|---|']
        for _,r in rows.iterrows(): lines.append(f'| {r.period} | {r.method} | {pct(r.false_alarm_rate)} ({pct(r.far_ci_low)}–{pct(r.far_ci_high)}) | `o4_quiet_comparison.csv` |')
    reset=read('o4_alarm_reset.csv')
    if reset is not None:
        r=reset[reset.method.eq('dense-max')]
        if len(r):
            x=r.iloc[0]
            lines+=['','Dense-max O4a FAR changes from '+pct(x.frozen_far)+' under the frozen threshold to '+pct(x.reset_far)+' in the leave-one-source-file-out reset diagnostic ('+pct(x.reset_far_ci_low)+'–'+pct(x.reset_far_ci_high)+'). Source: `runs/o4_alarm_reset.csv`.','']

    mix=read('report_tables/class_mix_drift.csv')
    if mix is not None:
        d=mix[mix.method.eq('dense-max')]
        lines+=['## Class-mix drift','', '| Mix | O3a AUROC (95% interval) | O3b AUROC (95% interval) | CSV |','|---|---:|---:|---|']
        for _,r in d.iterrows(): lines.append(f"| {r.class_mix.replace('_',' ')} | {auc(r.O3a_auroc)} ({auc(r.O3a_ci_low)}–{auc(r.O3a_ci_high)}) | {auc(r.O3b_auroc)} ({auc(r.O3b_ci_low)}–{auc(r.O3b_ci_high)}) | `class_mix_drift.csv` |")
    elif (C.RUNS/'drift_analysis_output.txt').exists():
        lines+=['## Class-mix drift','','See the O3a/O3b class-mix AUROC sections in `runs/drift_analysis_output.txt`. The parsed CSV table is not available.','']

    seeds=read('seed_check.csv')
    if seeds is not None:
        d=seeds[seeds.method.eq('dense-max')]
        lines+=['## Seed robustness','', '| Model | Validation main AUROC | O4a FAR (95% interval) | CSV |','|---|---:|---:|---|']
        for _,r in d.iterrows(): lines.append(f'| {r.model} | {auc(r.validation_main_inband_auroc)} | {pct(r.O4a_far)} ({pct(r.O4a_far_ci_low)}–{pct(r.O4a_far_ci_high)}) | `seed_check.csv` |')
        lines+=['','The frozen dense model remains the reported model. Source: `runs/seed_check.csv`.','']

    inj=read('realistic_injection_results.csv')
    if inj is not None:
        d=inj[(inj.waveform.eq('BBH_10_35_by_8_25'))&inj.method.isin(['dense-max','energy-max'])&inj.snr.isin([0,30])]
        lines+=['## Simulated BBH injection response','', '| Period | Method | Zero-signal baseline (95% interval) | Proxy SNR 30 (95% interval) | CSV |','|---|---|---:|---:|---|']
        for period in ['O3b matched','O4a']:
            for method in ['dense-max','energy-max']:
                z=d[(d.period.eq(period))&(d.method.eq(method))].set_index('snr')
                if 0 not in z.index or 30 not in z.index: continue
                lines.append(f'| {period} | {method} | {pct(z.loc[0,"flagged"])} ({pct(z.loc[0,"flagged_lo"])}–{pct(z.loc[0,"flagged_hi"])}) | {pct(z.loc[30,"flagged"])} ({pct(z.loc[30,"flagged_lo"])}–{pct(z.loc[30,"flagged_hi"])}) | `realistic_injection_results.csv` |')
        lines+=['','The zero-signal rows are the baseline. This is a simulated-signal response test using an SNR proxy, not a real-event detection. Background selection is recorded in `runs/realistic_injection_manifest.csv`; sampled injection parameters are in `runs/realistic_injection_params.csv`.','']

    adapt=read('adapt_o4a_results.csv')
    if adapt is not None:
        d=adapt[(adapt.metric.eq('false_alarm'))&adapt.method.eq('dense-max')]
        lines+=['## O4a adaptation','', '| Model / alarm rule | FAR (95% interval) | CSV |','|---|---:|---|']
        for _,r in d.iterrows(): lines.append(f'| {r.model} / {r.alarm_rule} | {pct(r.value)} ({pct(r.ci_low)}–{pct(r.ci_high)}) | `adapt_o4a_results.csv` |')
        lines+=['','The adaptation conclusion must be taken from these recorded comparisons, not inferred from the training loss.','']

    lines+=['![Existing CBC injection response curves.](../runs/realistic_injection_curves.png)','','![Existing simplified injection response curves.](../runs/injection_curves.png)','','## Conclusion','','The strain autoencoders compare favorably with the simple picture baseline on O3b, while strain energy is competitive on O3a. Dense-max quiet false alarms rise on the later matched-O3b and O4a samples, and resetting the alarm changes that behavior in the saved file-held-out diagnostic. Simulated BBH response is stronger for dense-max than for strain energy at the tested proxy amplitude, read together with its zero-signal baseline. No result claims a real gravitational-wave detection.','',
      '## Limitations and future work','',
      '- The O4 glitch labels are unavailable here; obtain validated labeled O4 data through Gravity Spy database access.','- Consider O4 fine tuning only with a clean labeled test set kept independent of training and calibration.','- The injection uses an SNR proxy, representative ASDs, and selected background files per period (`realistic_injection_manifest.csv`); build a full raw-strain injection and file-specific noise-estimation pipeline.','- Add more seeds and independent source files. Pieces in the same file are related, so file-cluster intervals are slightly narrow. Flagged percentages use model-specific alarms, and low-frequency/rare groups have smaller samples (`final_test_results.csv`).','- Complete a literature-based novelty check before making novelty claims.','']
    out=C.PROJECT/'docs'/'RESULTS_SUMMARY.md'; out.write_text('\n'.join(lines),encoding='utf-8'); print('Wrote',out)

    decisions=C.PROJECT/'docs'/'decisions.md'
    dtext=decisions.read_text(encoding='utf-8')
    marker='2026-12-11: POST-HOC result summary (generated):'
    if marker in dtext:
        dtext='\n'.join(line for line in dtext.splitlines() if not line.startswith(marker))+'\n'
        decisions.write_text(dtext,encoding='utf-8')


if __name__=='__main__': main()
