"""Compact end-of-run summary for run_all.ps1; all values are read from CSVs."""
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]/'runs'
def load(n):
 p=root/n
 return pd.read_csv(p) if p.exists() else None
def show(label, val): print(f'{label}: {val if val is not None else "UNAVAILABLE"}')
r=load('final_test_results.csv')
if r is not None:
 d=r[(r.group=='1 main in-band')&(r.method=='dense-max')]
 show('dense-max main AUROC O3a/O3b', '; '.join(f'{x.period}={x.auroc:.4f} [{x.auroc_lo:.4f},{x.auroc_hi:.4f}]' for _,x in d.iterrows()))
a=load('adapt_o4a_results.csv')
if a is not None:
 d=a[(a.metric=='false_alarm')&(a.method=='dense-max')]
 show('O4a adapt-test dense-max FAR frozen/reset/adapted', '; '.join(f'{x.alarm_rule}={x.value:.4f} [{x.ci_low:.4f},{x.ci_high:.4f}]' for _,x in d.iterrows()))
i=load('realistic_injection_results.csv')
if i is not None:
 d=i[(i.waveform=='BBH_10_35_by_8_25')&(i.snr.isin([0,30]))&(i.method=='dense-max')]
 show('BBH dense-max flagged at SNR 0/30', '; '.join(f'{x.period} SNR{x.snr}={x.flagged:.4f}' for _,x in d.iterrows()))
s=load('seed_check.csv')
if s is not None:
 d=s[s.method=='dense-max']; vals=d.validation_main_inband_auroc
 show('dense-max seed validation AUROC spread', f'{vals.min():.4f}–{vals.max():.4f}' if len(vals) else None)
log=root/'run_all_log.txt'
if log.exists():
 lines=[x for x in log.read_text(encoding='utf-8',errors='replace').splitlines() if 'VERDICT:' in x]
 show('adaptation verdict', lines[-1].split('VERDICT:',1)[-1].strip() if lines else None)
print('Main outputs: runs/seed_check.csv; runs/adapt_o4a_results.csv; runs/adapted_injection_results.csv; runs/report_tables/; runs/figures/; docs/RESULTS_SUMMARY.md')
