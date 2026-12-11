"""Build report-ready CSV tables from repository run CSVs and declared phase outputs."""
from pathlib import Path
import subprocess
import pandas as pd
import common as C

OUT = C.RUNS / 'report_tables'
TRACKED = set(subprocess.run(['git','ls-files','runs'], cwd=C.PROJECT, capture_output=True,
                              text=True).stdout.replace('\\','/').splitlines())
PHASE_OUTPUTS = {'runs/seed_check.csv','runs/adapt_o4a_results.csv','runs/adapted_injection_results.csv',
                 'runs/drift_analysis_output.txt'}


def read(name):
    rel = f'runs/{name}'
    path = C.RUNS / name
    if not path.exists():
        print(f'SKIP table source missing: {rel}'); return None
    if rel not in TRACKED and rel not in PHASE_OUTPUTS:
        print(f'SKIP untracked source not declared for table generation: {rel}'); return None
    return pd.read_csv(path)


def save(df, name):
    if df is not None and len(df):
        if 'header' not in df.columns:
            df=df.copy(); df.insert(0,'header','POST-HOC report table; derived from recorded CSV outputs')
        OUT.mkdir(parents=True, exist_ok=True); df.to_csv(OUT/name, index=False)
        print('Saved', OUT/name)
    elif df is not None: print(f'SKIP empty table: {name}')


def main():
    final = read('final_test_results.csv')
    final_fars = None
    if final is not None:
        main_auc = final[final.group.eq('1 main in-band')].copy()
        save(main_auc[['period','method','n_glitch','n_quiet','auroc','auroc_lo','auroc_hi']], 'main_inband_auroc.csv')
        save(final[['period','method','group','n_glitch','n_quiet','auroc','auroc_lo','auroc_hi','flagged','flagged_lo','flagged_hi']], 'class_group_metrics.csv')
        final_fars=final.groupby(['period','method'],as_index=False).first()
        final_fars=final_fars[final_fars.period.isin(['TEST O3a','TEST O3b'])][['period','method','n_quiet','far','far_lo','far_hi']]
        final_fars=final_fars.rename(columns={'n_quiet':'n','far':'false_alarm_rate','far_lo':'far_ci_low','far_hi':'far_ci_high'})
    quiet = read('o4_quiet_comparison.csv')
    if quiet is not None:
        quiet=quiet[['period','split','method','n','n_source_files','threshold','false_alarm_rate','far_ci_low','far_ci_high']]
        if final_fars is not None:
            final_fars['split']=final_fars.period.map({'TEST O3a':'test_o3a','TEST O3b':'test_o3b'})
            final_fars['n_source_files']=pd.NA; final_fars['threshold']=pd.NA
            final_fars['period']=final_fars.period.map({'TEST O3a':'O3a test','TEST O3b':'O3b test'})
            quiet=pd.concat([final_fars[quiet.columns],quiet],ignore_index=True)
        save(quiet, 'false_alarm_periods.csv')
    reset = read('o4_alarm_reset.csv')
    if reset is not None: save(reset, 'o4_alarm_reset.csv')
    drift_path = C.RUNS/'drift_analysis_output.txt'
    rel='runs/drift_analysis_output.txt'
    if drift_path.exists() and (rel in TRACKED or rel in PHASE_OUTPUTS):
        try:
            import re
            text=drift_path.read_text(encoding='utf-8')
            section=None; rows=[]
            for line in text.splitlines():
                if 'ALL 5 MAIN CLASSES' in line: section='with_scattered_light'
                elif 'WITHOUT Scattered_Light' in line: section='without_scattered_light'
                elif section and line.strip() and not line.lstrip().startswith(('===','method')):
                    m=re.match(r'^\s*(\S+)\s+([0-9.]+)\s+\(([0-9.]+)-([0-9.]+)\)\s+([0-9.]+)\s+\(([0-9.]+)-([0-9.]+)\)',line)
                    if m: rows.append(dict(class_mix=section,method=m.group(1),O3a_auroc=float(m.group(2)),O3a_ci_low=float(m.group(3)),O3a_ci_high=float(m.group(4)),O3b_auroc=float(m.group(5)),O3b_ci_low=float(m.group(6)),O3b_ci_high=float(m.group(7))))
            if rows: save(pd.DataFrame(rows),'class_mix_drift.csv')
            else: print('SKIP class-mix drift table: drift output format was not recognized')
        except Exception as e: print('SKIP unparsable drift output:',e)
    elif drift_path.exists(): print('SKIP drift output because source is not tracked yet:',rel)
    else: print('SKIP missing drift source:',rel)
    inj=read('realistic_injection_results.csv')
    rho=read('realistic_injection_rho50.csv')
    if inj is not None:
        subset=inj[inj.snr.isin([0,20,30])].pivot_table(
            index=['period','waveform','method'], columns='snr', values='flagged').reset_index()
        subset.columns=[f'snr_{int(c)}_flagged' if isinstance(c,(int,float)) else c for c in subset.columns]
        if rho is not None: subset=subset.merge(rho,on=['period','waveform','method'],how='left')
        save(subset,'realistic_injection_summary.csv')
    else: print('SKIP injection summary: results source missing')
    for src,dst in [('seed_check.csv','seed_check.csv'),('adapt_o4a_results.csv','adapt_o4a_results.csv')]:
        df=read(src)
        if df is not None: save(df,dst)
    print('Table source policy: tracked run CSVs and explicitly declared Phase B/C generated outputs only.')


if __name__=='__main__': main()
