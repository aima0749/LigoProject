"""Write a plain-language report conclusion using values read from run CSV files."""
import pandas as pd
import common as C

def read(name):
    p=C.RUNS/name
    if not p.exists(): return None
    return pd.read_csv(p)

def pct(x): return f'{100*float(x):.1f}%'
def auc(x): return f'{float(x):.3f}'

def main():
    lines=['# Results summary','',
      'This project compares frozen O3 anomaly scoring models and non-learning controls, then records post-hoc quiet-background and simulated injection analyses. No O4 glitch labels are available; O4 results describe background score behavior only. No result is a claim of real gravitational-wave detection.','',
      'All reported measurements below are read from the named CSV files. The frozen O3 test evaluation is an existing audit artifact; no test evaluation is repeated by this summary script.','']
    final=read('final_test_results.csv')
    if final is not None:
        d=final[final.group.eq('1 main in-band')]
        lines+=['## Main in-band ranking','', '| Period | Method | AUROC (95% interval) | CSV |','|---|---|---:|---|']
        for _,r in d.iterrows():
            lines.append(f"| {r.period} | {r.method} | {auc(r.auroc)} ({auc(r.auroc_lo)}–{auc(r.auroc_hi)}) | `final_test_results.csv` |")
        learned=d[d.method.isin(['dense-max','dense-top5','conv-max','conv-top5'])]
        energy=d[d.method.isin(['energy-max','energy-top5'])]
        lines+=['',f"The learned strain methods and strain-energy control are compared directly in the rows above; their ranking varies by period and score combination (`final_test_results.csv`).",'']
    else: lines+=['## Main in-band ranking','','Unavailable: `final_test_results.csv` is missing.','']
    mix_path=C.RUNS/'report_tables'/'class_mix_drift.csv'
    if mix_path.exists():
        mix=pd.read_csv(mix_path)
        lines+=['## Class-mix drift and Scattered_Light','', '| Class mix | Method | O3a AUROC (95% interval) | O3b AUROC (95% interval) | CSV |','|---|---|---:|---:|---|']
        for _,r in mix.iterrows(): lines.append(f"| {r.class_mix.replace('_',' ')} | {r.method} | {auc(r.O3a_auroc)} ({auc(r.O3a_ci_low)}–{auc(r.O3a_ci_high)}) | {auc(r.O3b_auroc)} ({auc(r.O3b_ci_low)}–{auc(r.O3b_ci_high)}) | `class_mix_drift.csv` |")
    else: lines+=['## Class-mix drift and Scattered_Light','','Unavailable: parsed `class_mix_drift.csv` was not produced from `drift_analysis_output.txt`.','']
    quiet=read('o4_quiet_comparison.csv')
    if quiet is not None:
        d=quiet[quiet.method.eq('dense-max')]
        lines+=['## Quiet-background false alarms','', '| Period | Dense-max FAR (95% file-cluster interval) | CSV |','|---|---:|---|']
        for _,r in d.iterrows(): lines.append(f'| {r.period} | {pct(r.false_alarm_rate)} ({pct(r.far_ci_low)}–{pct(r.far_ci_high)}) | `o4_quiet_comparison.csv` |')
    else: lines+=['## Quiet-background false alarms','','Unavailable: `o4_quiet_comparison.csv` is missing.']
    reset=read('o4_alarm_reset.csv')
    if reset is not None:
        d=reset[reset.method.eq('dense-max')]
        lines+=['','The existing O4a leave-one-source-file-out reset comparison is listed here (calibration and evaluation are held out by file):','', '| Method | Frozen FAR | Reset FAR (95% interval) | CSV |','|---|---:|---:|---|']
        for _,r in d.iterrows(): lines.append(f"| {r.method} | {pct(r.frozen_far)} | {pct(r.reset_far)} ({pct(r.reset_far_ci_low)}–{pct(r.reset_far_ci_high)}) | `o4_alarm_reset.csv` |")
    inj=read('realistic_injection_results.csv')
    if inj is not None:
        bb=inj[(inj.waveform=='BBH_10_35_by_8_25') & inj.method.isin(['energy-max','dense-max','conv-max']) & inj.snr.isin([0,30])]
        lines+=['','## Simulated injection response','', '| Period | Waveform | Method | SNR proxy | Flagged fraction (95% file interval) | CSV |','|---|---|---|---:|---:|---|']
        for _,r in bb.iterrows(): lines.append(f'| {r.period} | BBH | {r.method} | {r.snr} | {pct(r.flagged)} ({pct(r.flagged_lo)}–{pct(r.flagged_hi)}) | `realistic_injection_results.csv` |')
        lines+=['','SNR-0 rows are the zero-signal baseline for every injection comparison (`realistic_injection_results.csv`).']
        manifest=read('realistic_injection_manifest.csv')
        if manifest is not None and len(manifest):
            nfiles=', '.join(f"{r.period}: {int(r.n_background_files)}" for _,r in manifest.iterrows())
            window='; '.join(f"{float(r.analysis_window_seconds):g}-second window" for _,r in manifest.iterrows()) if 'analysis_window_seconds' in manifest else 'short analysis window'
            lines.append(f'Injection background coverage: {nfiles} selected source files by period and {window} (`realistic_injection_manifest.csv`).')
    else: lines+=['','## Simulated injection response','','Unavailable: `realistic_injection_results.csv` is missing.']
    seed=read('seed_check.csv')
    if seed is not None:
        d=seed[seed.method.eq('dense-max')]
        lines+=['','## Seed robustness','', '| Model | Validation main AUROC | O4a quiet FAR (95% interval) | CSV |','|---|---:|---:|---|']
        for _,r in d.iterrows(): lines.append(f"| {r.model} | {auc(r.validation_main_inband_auroc)} | {pct(r.O4a_far)} ({pct(r.O4a_far_ci_low)}–{pct(r.O4a_far_ci_high)}) | `seed_check.csv` |")
    adapt=read('adapt_o4a_results.csv')
    if adapt is not None:
        d=adapt[(adapt.metric=='false_alarm') & adapt.method.eq('dense-max')]
        lines+=['','## O4a adaptation','', '| Model/rule | Adapt-test FAR (95% interval) | CSV |','|---|---:|---|']
        for _,r in d.iterrows(): lines.append(f'| {r.model} / {r.alarm_rule} | {pct(r.value)} ({pct(r.ci_low)}–{pct(r.ci_high)}) | `adapt_o4a_results.csv` |')
        s=adapt[adapt.metric.eq('validation_main_inband_auroc')]
        if len(s):
            lines.append('')
            for _,r in s.iterrows(): lines.append(f"O3 validation main in-band AUROC for {r.method} {r.model}: {auc(r.value)} (`adapt_o4a_results.csv`).")
        inj_adapt=read('adapted_injection_results.csv')
        if inj_adapt is not None:
            sens_rows=inj_adapt[(inj_adapt.waveform=='BBH_10_35_by_8_25')&(inj_adapt.method=='dense-max')&inj_adapt.snr.isin([0,30])]
            lines+=['','Adapted injection response (BBH, dense-max):','', '| Model | SNR proxy | Flagged fraction (95% file interval) | CSV |','|---|---:|---:|---|']
            for _,r in sens_rows.iterrows(): lines.append(f'| {r.model} | {r.snr} | {pct(r.flagged)} ({pct(r.flagged_ci_low)}–{pct(r.flagged_ci_high)}) | `adapted_injection_results.csv` |')
            # Mirror the predeclared verdict using the saved FAR, O3 validation AUROC, and injection CSVs.
            fr={r.method:r.value for _,r in d.iterrows() if r.alarm_rule=='frozen_reset'}
            ar={r.method:r.value for _,r in d.iterrows() if r.alarm_rule=='adapted'}
            reset_same=len(fr)==2 and all(abs(fr[m]-ar[m]) <= .01 for m in fr if m in ar)
            sens_drop=any(float(g[(g.method==m)&(g.model=='frozen')].value.iloc[0])-float(g[(g.method==m)&(g.model=='adapted')].value.iloc[0])>.02 for m in ['dense-max','dense-top5'] for g in [adapt[adapt.metric.eq('validation_main_inband_auroc')]])
            response_drop=False
            for _,rr in inj_adapt[inj_adapt.snr.gt(0)&inj_adapt.model.eq('frozen+reset')].iterrows():
                aa=inj_adapt[(inj_adapt.model=='adapted')&(inj_adapt.waveform==rr.waveform)&(inj_adapt.method==rr.method)&(inj_adapt.snr==rr.snr)]
                if len(aa) and rr.flagged-float(aa.iloc[0].flagged)>.05: response_drop=True
            verdict='reset is sufficient' if reset_same else ('trade-off' if sens_drop or response_drop else ('adaptation helps' if all(ar[m]<fr[m] for m in ar if m in fr) else 'trade-off'))
            lines+=['',f'Predeclared adaptation verdict: **{verdict}** (`adapt_o4a_results.csv`, `adapted_injection_results.csv`).']
    lines+=['','## Limitations','',
      '- The CNN test values were seen once earlier in Colab; bootstrap intervals are slightly narrow because pieces from the same source file are related.',
      '- These post-hoc analyses are exploratory. Flagged percentages are not directly comparable across models because each uses its own validation alarm threshold.',
      '- Low-frequency and rare classes have small sample counts; consult `final_test_results.csv` for the class counts and intervals.',
      '- O4 has no glitch labels in this dataset. The O4a labelled-glitch attempt failed and is documented in `docs/decisions.md`; O4 results use quiet background and simulated injections only.',
      '- The injection is simplified: it uses an SNR proxy, representative ASD, and a small selection of source files per period. See `realistic_injection_manifest.csv` and `realistic_injection_results.csv` for source-file counts and the zero-signal baseline.',
      '- This is not a real gravitational-wave detection result. Novelty has not been checked with a literature search.','',
      '## Conclusion and future work','',
      'The frozen strain models provide useful anomaly scores on the evaluated O3 data, while later quiet-background comparisons show that alarm rates can drift across periods. Alarm resetting and quiet-only adaptation are post-hoc operational checks; without O4 glitch labels they cannot establish O4 glitch sensitivity. Keep the frozen model as the reported model, disclose all post-hoc analyses, and treat simulated injections as an amplitude-response check.','',
      'Future work: obtain a validated independent labeled O4 set; estimate file-level uncertainty with more source files; calibrate thresholds on a prespecified representative quiet period; and perform a focused literature review before making novelty claims.','']
    path=C.PROJECT/'docs'/'RESULTS_SUMMARY.md'; path.write_text('\n'.join(lines),encoding='utf-8'); print('Wrote',path)
    decisions=C.PROJECT/'docs'/'decisions.md'
    dtext=decisions.read_text(encoding='utf-8')
    marker='2026-12-11: POST-HOC result summary (generated):'
    summary_line=marker+' See docs/RESULTS_SUMMARY.md and runs/report_tables/ for CSV-backed O3 ranking, quiet-background drift, injection response, seed robustness, and (when available) frozen/reset/adapted O4a comparison. Missing sources and skipped outputs are recorded by make_report_tables.py and make_figures.py.'
    existing=[line for line in dtext.splitlines() if not line.startswith(marker)]
    existing.append(summary_line)
    decisions.write_text('\n'.join(existing)+'\n',encoding='utf-8')
    print('Updated post-hoc result summary in',decisions)

if __name__=='__main__': main()
