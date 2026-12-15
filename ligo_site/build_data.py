import pandas as pd, json, math
R='LigoProject/runs/'
def nn(x): return None if (x is None or (isinstance(x,float) and math.isnan(x))) else round(float(x),6)
ft=pd.read_csv(R+'final_test_results.csv'); ft=ft[ft.group=='1 main in-band']
auroc=[{'period':r.period.replace('TEST ',''),'method':r.method,'auroc':nn(r.auroc),'lo':nn(r.auroc_lo),'hi':nn(r.auroc_hi),'flagged':nn(r.flagged),'flo':nn(r.flagged_lo),'fhi':nn(r.flagged_hi),'n_glitch':int(r.n_glitch),'n_quiet':int(r.n_quiet)} for r in ft.itertuples()]
fa=pd.read_csv(R+'report_tables/false_alarm_periods.csv').iloc[:,1:]
fa=fa[fa.period.isin(['O3a test','O3b test','O3b matched','O4a'])]
far=[{'period':r.period,'method':r.method,'v':nn(r.false_alarm_rate),'lo':nn(r.far_ci_low),'hi':nn(r.far_ci_high)} for r in fa.itertuples()]
inj=pd.read_csv(R+'report_tables/realistic_injection_summary.csv').iloc[:,1:]
injection=[{'period':r.period,'wf':r.waveform.split('_')[0],'method':r.method,'snr':[nn(r.snr_0_flagged),nn(r.snr_20_flagged),nn(r.snr_30_flagged)],'rho50':nn(r.rho50)} for r in inj.itertuples()]
ad=pd.read_csv(R+'adapt_o4a_results.csv'); ad=ad[(ad.metric=='false_alarm')&(ad.method=='dense-max')]
adapt=[{'label':f'{r.model} / {r.alarm_rule}','v':nn(r.value),'lo':nn(r.ci_low),'hi':nn(r.ci_high)} for r in ad.itertuples()]
sd=pd.read_csv(R+'report_tables/seed_check.csv').iloc[:,1:]; sd=sd[sd.method=='dense-max']
seeds=[{'model':r.model,'auroc':nn(r.validation_main_inband_auroc),'far':nn(r.O4a_far),'lo':nn(r.O4a_far_ci_low),'hi':nn(r.O4a_far_ci_high)} for r in sd.itertuples()]
rs=pd.read_csv(R+'o4_alarm_reset.csv'); rs=rs.iloc[:,1:] if rs.columns[0]=='header' else rs
reset=[{'method':r.method,'frozen':nn(r.frozen_far),'reset':nn(r.reset_far),'lo':nn(r.reset_far_ci_low),'hi':nn(r.reset_far_ci_high)} for r in rs.itertuples()]
cm=pd.read_csv(R+'report_tables/class_mix_drift.csv').iloc[:,1:]
mix=[{'mix':r.class_mix,'method':r.method,'o3a':nn(r.O3a_auroc),'o3b':nn(r.O3b_auroc)} for r in cm.itertuples()]
gm=pd.read_csv(R+'report_tables/class_group_metrics.csv').iloc[:,1:]
groups=[{'period':r.period.replace('TEST ',''),'method':r.method,'group':'main' if r.group.startswith('1') else 'low','auroc':nn(r.auroc),'n':int(r.n_glitch)} for r in gm.itertuples()]
sp=[('Train (quiet)',7627),('Validation quiet',1200),('Validation glitches',136),('O3a test',1739),('O3b test',1760),('O3b matched quiet',1160),('O4a quiet',1200)]
D=dict(auroc=auroc,far=far,injection=injection,adapt=adapt,seeds=seeds,reset=reset,mix=mix,splits=sp,groups=groups)
open('js/data.js','w').write('window.LIGO_DATA='+json.dumps(D,separators=(',',':'))+';')
print(len(auroc),len(far),len(injection),adapt,seeds,reset[:1])
