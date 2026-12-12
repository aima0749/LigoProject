"""Create report figures from saved CSVs; missing data sources are skipped explicitly."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as C

OUT=C.RUNS/'figures'

def load(name):
    p=C.RUNS/name
    if not p.exists(): print(f'SKIP figure source missing: runs/{name}'); return None
    return pd.read_csv(p)

def done(fig,name):
    OUT.mkdir(parents=True,exist_ok=True); fig.tight_layout(); fig.savefig(OUT/name,dpi=200); plt.close(fig); print('Saved',OUT/name)

def main():
    r=load('final_test_results.csv')
    if r is not None:
        d=r[r.group.eq('1 main in-band')]
        if len(d):
            fig,ax=plt.subplots(figsize=(10,5)); methods=list(d.method.unique()); x=np.arange(len(methods)); w=.36
            for j,period in enumerate(['TEST O3a','TEST O3b']):
                a=d[d.period.eq(period)].set_index('method').reindex(methods)
                ax.bar(x+(j-.5)*w,a.auroc,width=w,label=period,yerr=[a.auroc-a.auroc_lo,a.auroc_hi-a.auroc],capsize=3)
            ax.set_xticks(x,methods,rotation=35,ha='right'); ax.set_ylabel('Main in-band AUROC'); ax.set_title('POST-HOC report of frozen O3 test AUROC by method'); ax.legend(); done(fig,'01_auroc_o3a_o3b.png')
            p=r.pivot_table(index='method',columns=['period','group'],values='auroc')
            fig,ax=plt.subplots(figsize=(11,6)); im=ax.imshow(p.to_numpy(),aspect='auto',vmin=0,vmax=1,cmap='viridis')
            ax.set_yticks(range(len(p.index)),p.index); ax.set_xticks(range(len(p.columns)),[f'{a}\n{b}' for a,b in p.columns],rotation=45,ha='right')
            ax.set_title('POST-HOC AUROC by glitch group and O3 test period'); fig.colorbar(im,ax=ax,label='AUROC'); done(fig,'02_group_auroc_heatmap.png')
        else: print('SKIP AUROC figures: main in-band rows missing')
    quiet=load('o4_quiet_comparison.csv')
    if quiet is not None:
        d=quiet.copy()
        if r is not None:
            q=r.groupby(['period','method'],as_index=False).first()
            q=q.rename(columns={'period':'period_test','far':'false_alarm_rate','far_lo':'far_ci_low','far_hi':'far_ci_high'})
            q['period']=q.period_test.map({'TEST O3a':'O3a test','TEST O3b':'O3b test'}); d=pd.concat([d,q.dropna(subset=['period'])],ignore_index=True,sort=False)
        if len(d):
            fig,ax=plt.subplots(figsize=(12,6));
            for method,g in d.groupby('method'):
                g=g.groupby('period',as_index=False).first(); ax.plot(g.period,100*g.false_alarm_rate,marker='o',label=method)
            ax.axhline(1,color='black',ls='--',label='1% target'); ax.set_ylabel('False alarms (%)'); ax.set_title('POST-HOC false-alarm rate by period and method'); ax.legend(ncol=2,fontsize=8); ax.tick_params(axis='x',rotation=25); done(fig,'03_false_alarm_periods.png')
    reset=load('o4_alarm_reset.csv')
    if reset is not None:
        d=reset[reset.method.isin(['dense-max','dense-top5'])]
        if len(d):
            fig,ax=plt.subplots(figsize=(8,5)); x=np.arange(len(d)); ax.bar(x-.18,100*d.frozen_far,.36,label='Frozen O3 threshold'); ax.bar(x+.18,100*d.reset_far,.36,label='Reset, leave-one-file-out')
            ax.set_xticks(x,d.method); ax.set_ylabel('False alarms (%)'); ax.set_title('POST-HOC O4a alarm reset comparison'); ax.legend(); done(fig,'04_o4a_alarm_reset.png')
    drift_path=C.RUNS/'report_tables'/'class_mix_drift.csv'
    if drift_path.exists():
        drift=pd.read_csv(drift_path); fig,ax=plt.subplots(figsize=(9,5)); methods=list(drift.method.unique()); x=np.arange(len(methods)); w=.18
        for i,(mix,label) in enumerate([('with_scattered_light','With Scattered_Light'),('without_scattered_light','Without Scattered_Light')]):
            for j,period in enumerate(['O3a','O3b']):
                d=drift[drift.class_mix.eq(mix)].set_index('method').reindex(methods)
                ax.bar(x+(i*2+j-1.5)*w,d[f'{period}_auroc'],w,label=f'{period}, {label}')
        ax.set_xticks(x,methods,rotation=30,ha='right'); ax.set_ylabel('Class-mix adjusted AUROC'); ax.set_title('POST-HOC O3a to O3b AUROC with fixed O3a class mix'); ax.legend(fontsize=8); done(fig,'05_class_mix_drift.png')
    else: print('SKIP class-mix drift figure: parsed class_mix_drift.csv missing')
    inj=load('realistic_injection_results.csv')
    if inj is not None:
        fams=list(inj.waveform.unique()); fig,axes=plt.subplots(1,len(fams),figsize=(5*len(fams),4.5),sharey=True); axes=np.atleast_1d(axes)
        for ax,fam in zip(axes,fams):
            d=inj[(inj.waveform==fam)&inj.method.isin(['energy-max','dense-max','conv-max'])]
            for (method,period),g in d.groupby(['method','period']):
                g=g.sort_values('snr'); ax.plot(g.snr,100*g.flagged,marker='o',label=f'{method} {period}')
                ax.fill_between(g.snr,100*g.flagged_lo,100*g.flagged_hi,alpha=.1)
                z=g[g.snr.eq(0)]
                if len(z): ax.scatter(z.snr,100*z.flagged,marker='s',facecolors='none',edgecolors='black',zorder=5)
            ax.axvline(0,color='black',ls=':',label='SNR-0 baseline'); ax.set_title(fam.replace('_',' ')); ax.set_xlabel('SNR proxy'); ax.grid(alpha=.2)
        axes[0].set_ylabel('Flagged (%)'); axes[0].legend(fontsize=7); fig.suptitle('POST-HOC simulated injection response; SNR-0 baseline marked'); done(fig,'06_realistic_injection_curves.png')
    rho=load('realistic_injection_rho50.csv')
    if rho is not None and len(rho):
        fig,ax=plt.subplots(figsize=(12,5)); rho['key']=rho.period+' | '+rho.waveform+' | '+rho.method
        ax.bar(np.arange(len(rho)),rho.rho50); ax.set_xticks(np.arange(len(rho)),rho.key,rotation=75,ha='right',fontsize=7); ax.set_ylabel('rho50 (SNR proxy)'); ax.set_title('POST-HOC injection rho50 comparison'); done(fig,'07_rho50.png')
    seeds=load('seed_check.csv')
    if seeds is not None:
        d=seeds[seeds.method.eq('dense-max')];
        if len(d):
            fig,axs=plt.subplots(1,2,figsize=(10,4)); axs[0].bar(d.model,d.validation_main_inband_auroc); axs[0].set_ylabel('Validation AUROC'); axs[0].tick_params(axis='x',rotation=30)
            axs[1].bar(d.model,100*d.O4a_far,yerr=[100*(d.O4a_far-d.O4a_far_ci_low),100*(d.O4a_far_ci_high-d.O4a_far)],capsize=3); axs[1].set_ylabel('O4a FAR (%)'); axs[1].tick_params(axis='x',rotation=30); fig.suptitle('POST-HOC dense seed robustness'); done(fig,'08_seed_robustness.png')
    adapt=load('adapt_o4a_results.csv')
    if adapt is not None:
        d=adapt[(adapt.metric=='false_alarm')&adapt.method.isin(['dense-max','dense-top5'])]
        if len(d):
            fig,ax=plt.subplots(figsize=(9,5)); labels=d.method+' '+d.alarm_rule; x=np.arange(len(d)); ax.bar(x,100*d.value,yerr=[100*(d.value-d.ci_low),100*(d.ci_high-d.value)],capsize=3)
            ax.set_xticks(x,labels,rotation=35,ha='right'); ax.set_ylabel('False alarms (%)'); ax.set_title('POST-HOC O4a adaptation: quiet false alarms'); done(fig,'09_adaptation_far.png')
        a=adapt[adapt.metric.eq('validation_main_inband_auroc')]
        if len(a):
            fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(a)); ax.bar(x,a.value); ax.set_xticks(x,a.method+' '+a.model,rotation=35,ha='right'); ax.set_ylabel('Main in-band AUROC'); ax.set_title('POST-HOC O3 validation sensitivity: frozen vs adapted'); done(fig,'09b_adaptation_sensitivity.png')
    # A qualitative pair of saved validation pictures; choose the first quiet and
    # first labelled-glitch rows, never the test splits. Axis units are pixels.
    try:
        Xq,Mq=C.load_split('val'); Xg,Mg=C.load_split('valg')
        qidx=np.flatnonzero(Mq.kind.eq('quiet').to_numpy())
        gidx=np.flatnonzero(Mg.kind.eq('glitch').to_numpy())
        if len(qidx) and len(gidx):
            fig,axes=plt.subplots(1,2,figsize=(9,4))
            axes[0].imshow(Xq[qidx[0]],origin='lower',aspect='auto',cmap='magma'); axes[0].set_title('Validation quiet example (first row)')
            axes[1].imshow(Xg[gidx[0]],origin='lower',aspect='auto',cmap='magma'); axes[1].set_title('Validation labelled-glitch example (first row)')
            for ax in axes: ax.set_xlabel('Time pixel bin'); ax.set_ylabel('Frequency pixel bin')
            fig.suptitle('Qualitative validation examples; not a scored selection')
            done(fig,'10_validation_examples.png')
        else: print('SKIP validation example figure: no quiet or labelled-glitch rows')
    except Exception as exc:
        print(f'SKIP validation example figure: validation picture arrays unavailable ({type(exc).__name__})')
    print('Any skipped source-dependent figures are listed above.')

if __name__=='__main__': main()
