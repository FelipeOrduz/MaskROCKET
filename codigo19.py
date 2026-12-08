"""Stage 19: publication figures and tables. Read-only analysis of frozen CSV results.
No training, inference, dataset archive access, or new statistical tests.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

MANIFEST='8641cf3e24f0c5a2bdf5fd76453c5a02e7a7e37f7a94ed0708a6dd2f554d4a74'
NAMES={'gap_weighted':'MaskROCKET','official_linear':'MiniROCKET (1,008)',
       'support_valid':'Support Valid','support_weighted':'Support Weighted',
       'rocket_1000_linear':'ROCKET (1,000 kernels)','minirocket_9996_linear':'MiniROCKET (9,996)',
       'multirocket_1008_linear':'MultiROCKET (reduced)','catch24_linear':'Catch24',
       'dtw_linear':'DTW + linear','dtw_arow':'DTW-AROW (reimplementation)'}
MECH={'random':'Random','block':'Block','intermittent':'Intermittent','value_dependent':'Value-dependent'}
DESCRIPTORS={'series_length':'Series length','n_train':'Training size','n_classes':'Number of classes',
             'imbalance_ratio':'Class imbalance','lag1_autocorrelation_median':'Lag-1 autocorrelation',
             'normalized_roughness_median':'Normalized roughness'}
CORE=set(NAMES)-{'dtw_linear','dtw_arow'}

def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def read_checked(folder,name,summary):
    p=folder/name
    need(sha(p)==summary['output_sha256'][name],'Hash mismatch: '+str(p))
    return pd.read_csv(p)

def setup_plot():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit('Matplotlib is required for figures. Run: python -m pip install matplotlib') from exc
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelsize':9,'axes.titlesize':10,
                         'figure.dpi':130,'savefig.dpi':300,'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.grid':False,'legend.frameon':False})
    return plt

def validate(g,p,methods,conditions,corr,matched,eff):
    a=g[g.scope=='all88']
    need(len(a)==104 and set(a.method)==CORE and a.n_datasets.eq(88).all(),'Invalid all88 coverage')
    need(not a.duplicated(['method','mechanism','requested_pct']).any(),'Duplicate global cells')
    expected={('clean',0)}|{(m,r) for m in MECH for r in [20,50,80]}
    need(all(set(zip(z.mechanism,z.requested_pct))==expected for _,z in a.groupby('method')),'Missing conditions')
    need(len(p)==88 and p.dataset.is_unique and p.family.nunique()==47,'Invalid paired dataset coverage')
    need(np.allclose(p.delta,p.gap_weighted-p.official_linear,rtol=0,atol=1e-12),'Delta mismatch')
    need(len(methods)==7 and set(methods.comparator)==CORE-{'gap_weighted'},'Missing secondary comparisons')
    need(len(conditions)==16 and not conditions.duplicated(['mechanism','requested_pct']).any(),'Invalid condition table')
    need(set(conditions.mechanism)==set(MECH) and set(conditions.requested_pct.astype(str))=={'20','50','80','mean'},'Unexpected conditions')
    need(len(corr)==6 and set(corr.descriptor)==set(DESCRIPTORS),'Missing descriptors')
    need(len(eff)==4 and eff.n_datasets.eq(8).all() and eff.n_missing_conditions.eq(32).all(),'Invalid efficiency coverage')
    need(set(eff.method)=={'official_linear','gap_weighted','dtw_linear','dtw_arow'},'Invalid efficiency methods')
    for k,z in matched[matched.method.isin(eff.method)&matched.requested_pct.eq(50)].groupby('method'):
        need(len(z)==4 and z.n_datasets.eq(8).all() and set(z.mechanism)==set(MECH),'Invalid matched coverage '+k)
    for c in ['accuracy','balanced_accuracy','macro_f1']:
        need(a[c].between(0,1).all(),'Invalid metric '+c)
    clean=a[a.requested_pct.eq(0)].set_index('method')
    need(np.allclose(clean.loc['gap_weighted',['accuracy','balanced_accuracy','macro_f1']].to_numpy(float),clean.loc['official_linear',['accuracy','balanced_accuracy','macro_f1']].to_numpy(float),rtol=0,atol=1e-12),'Clean mismatch')
    v=a[a.requested_pct.gt(0)].groupby('method').macro_f1.mean()
    need(np.isclose(v.gap_weighted-v.official_linear,p.delta.mean(),atol=1e-12,rtol=0),'Global/paired mismatch')
    return a

def render(out,g,p,methods,conditions,corr,matched,eff):
    a=validate(g,p,methods,conditions,corr,matched,eff)
    out.mkdir(parents=True,exist_ok=True); plt=setup_plot()
    blue='#176C86'; grey='#646B73'; orange='#C46B2D'; files=[]
    def save(fig,stem):
        for suffix in ['pdf','svg','png']:
            path=out/(stem+'.'+suffix);fig.savefig(path,bbox_inches='tight',facecolor='white');files.append(path.name)
        plt.close(fig)
    def table(df,stem):
        path=out/(stem+'.csv');df.to_csv(path,index=False,encoding='utf-8-sig');files.append(path.name)
    # 1: robustness curves, fixed common axes.
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.1),sharex=True,sharey=True,layout='constrained')
    for ax,(m,label) in zip(axs.flat,MECH.items()):
        for k,color,marker,ls in [('official_linear',grey,'s','--'),('gap_weighted',blue,'o','-')]:
            z=a[(a.method==k)&((a.mechanism==m)|(a.requested_pct==0))].sort_values('requested_pct')
            ax.plot(z.requested_pct,100*z.macro_f1,marker=marker,ls=ls,color=color,lw=1.7,label=NAMES[k])
        ax.set_title(label,loc='left');ax.set_ylim(0,100);ax.set_xticks([0,20,50,80]);ax.grid(axis='y',alpha=.2)
    axs[0,0].legend(loc='lower left',fontsize=8);fig.supxlabel('Missing observations (%)');fig.supylabel('Macro-F1 (%)')
    save(fig,'fig01_robustness_curves')
    # 2: method means. Descriptive ranks only.
    rank=a[a.requested_pct.gt(0)].groupby('method',as_index=False)[['accuracy','balanced_accuracy','macro_f1']].mean().sort_values('macro_f1',ascending=False)
    rank.insert(1,'label',rank.method.map(NAMES));table(rank,'table01_confirmatory_ranking')
    z=rank.iloc[::-1];fig,ax=plt.subplots(figsize=(6.5,3.5),layout='constrained')
    bars=ax.barh(z.label,100*z.macro_f1,color=[blue if k=='gap_weighted' else grey for k in z.method],height=.65)
    ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8);ax.set_xlim(0,100);ax.set_xlabel('Mean Macro-F1 (%)');ax.grid(axis='x',alpha=.2)
    save(fig,'fig02_confirmatory_ranking')
    # 3: forest with family bootstrap, raw intervals and adjusted tests.
    z=methods.copy();z['label']=z.comparator.map(NAMES);z=z.iloc[::-1].reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(7.0,3.8),layout='constrained')
    for i,r in z.iterrows():
        color=blue if r.p_family_holm_7<.05 else grey
        ax.plot([100*r.family_ci_low,100*r.family_ci_high],[i,i],color=color,lw=1.6)
        ax.scatter(100*r.mean_delta,i,color=color,s=32,zorder=3)
    ax.axvline(0,color='black',ls=':',lw=1);ax.set_yticks(range(len(z)),z.label);ax.set_xlabel('MaskROCKET − comparator (Macro-F1, pp)')
    ax.set_title('Family-cluster bootstrap 95% CIs (unadjusted)',loc='left');ax.grid(axis='x',alpha=.18)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0],[0],marker='o',color=blue,label='Holm-adjusted p < 0.05'),Line2D([0],[0],marker='o',color=grey,label='Not significant')],fontsize=8,loc='lower right')
    save(fig,'fig03_paired_forest');table(methods,'table02_paired_methods')
    # 4: all conditions, mark significance after the 12-condition Holm correction.
    q=conditions.copy();q['requested_pct']=q.requested_pct.astype(str);q=q[q.requested_pct.ne('mean')]
    order=['random','block','intermittent','value_dependent'];rates=['20','50','80']
    v=q.pivot(index='mechanism',columns='requested_pct',values='mean_delta').loc[order,rates]*100
    sig=q.pivot(index='mechanism',columns='requested_pct',values='p_family_holm').loc[order,rates]<.05
    fig,ax=plt.subplots(figsize=(5.7,3.2),layout='constrained');lim=max(1,float(np.abs(v.to_numpy()).max()))
    im=ax.imshow(v,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(3),[x+'%' for x in rates]);ax.set_yticks(range(4),[MECH[k] for k in order]);ax.set_xlabel('Missing observations')
    for i in range(4):
        for j in range(3):
            x=v.iloc[i,j];ax.text(j,i,f'{x:+.2f}'+('*' if sig.iloc[i,j] else ''),ha='center',va='center',color='white' if abs(x)>.60*lim else 'black',fontsize=10)
    fig.colorbar(im,ax=ax,label='Macro-F1 difference (pp)');ax.set_title('* Holm-adjusted p < 0.05',loc='left',fontsize=9)
    save(fig,'fig04_condition_effects');table(conditions,'table03_condition_statistics')
    # 5: all 88 dataset-level effects, not independent observations within families.
    z=p.sort_values('delta').reset_index(drop=True);fig,ax=plt.subplots(figsize=(7.0,3.4),layout='constrained')
    ax.bar(np.arange(1,len(z)+1),100*z.delta,color=[blue if x>0 else orange for x in z.delta],width=.85)
    ax.axhline(0,color='black',lw=.8);ax.axhline(100*z.delta.mean(),color=grey,ls='--',lw=1,label=f'Mean = {100*z.delta.mean():.2f} pp')
    ax.set_xlabel('Datasets ordered by paired effect (n = 88)');ax.set_ylabel('Macro-F1 difference (pp)');ax.legend(loc='upper left');ax.grid(axis='y',alpha=.18)
    save(fig,'fig05_dataset_effects');table(z,'table04_dataset_effects')
    # 6: exploratory correlation, no p-values or causal claims.
    z=corr.set_index('descriptor').loc[list(DESCRIPTORS)].iloc[::-1];y=np.arange(len(z))
    fig,ax=plt.subplots(figsize=(6.4,3.5),layout='constrained');ax.barh(y-.18,z.spearman_dataset,height=.32,color=grey,label='88 datasets');ax.barh(y+.18,z.spearman_family_medians,height=.32,color=blue,label='47 family medians')
    ax.set_yticks(y,[DESCRIPTORS[k] for k in z.index]);ax.axvline(0,color='black',lw=.8);ax.set_xlim(-1,1);ax.set_xlabel('Spearman correlation (descriptive)');ax.legend(loc='lower right',fontsize=8);ax.grid(axis='x',alpha=.18)
    save(fig,'fig06_descriptor_correlations');table(corr,'table05_descriptor_correlations')
    # 7: truly matched stage14/15 scope: exactly 8 development datasets, 50% loss.
    perf=matched[matched.requested_pct.eq(50)&matched.method.isin(eff.method)].groupby('method',as_index=False).macro_f1.mean()
    z=eff.merge(perf,on='method',validate='one_to_one');need(len(z)==4,'Incomplete matched efficiency')
    table(z,'table06_matched_efficiency_50pct');fig,ax=plt.subplots(figsize=(6.4,3.6),layout='constrained')
    for _,r in z.iterrows():
        k=r.method;x=r.median_ms_per_query;y=100*r.macro_f1
        ax.scatter(x,y,color=blue if k=='gap_weighted' else grey,s=45)
        ax.annotate(NAMES[k],(x,y),xytext=(5,6),textcoords='offset points',fontsize=8)
    ax.set_xscale('log');ax.set_xlim(z.median_ms_per_query.min()*.7,z.median_ms_per_query.max()*2.0);ax.set_ylim(0,100)
    ax.set_xlabel('Median amortized latency per query (ms; log scale)');ax.set_ylabel('Mean Macro-F1 (%)');ax.set_title('Matched development subset (8 datasets, 50% loss)',loc='left');ax.grid(alpha=.18)
    save(fig,'fig07_matched_accuracy_latency')
    table(a,'table07_confirmatory_conditions');table(g[g.scope.eq('dtw_matched')],'table08_specialist_subset')
    return files

def run(root):
    base=root/'resultados'; f16=base/'16_confirmatorio';f17=base/'17_estadistica';f18=base/'18_heterogeneidad';f14=base/'14_dtw_especializado';f15=base/'15_memoria_dtw'
    s16=load(f16/'confirmatory_summary.json');s17=load(f17/'statistics_summary.json');s18=load(f18/'heterogeneity_summary.json');s14=load(f14/'dtw_summary.json');s15=load(f15/'memory_summary.json')
    need(s16['confirmatory_verified'] and not s16['issues'] and s16['config_sha256']==MANIFEST and s16['rows']==43188,'Stage16 not verified')
    need(s17['verified'] and s18['verified'] and s17['source_manifest']==s18['source_manifest']==MANIFEST and s17['primary']==s16['primary'],'Stage17/18 mismatch')
    need(s18['models_fitted']==0 and s18['series_read']==0,'Unexpected Stage18 computation')
    need(s14['dtw_verified'] and s15['memory_verified'] and not s14['issues'] and not s15['issues'] and s14['n_selected']==s15['n_datasets']==8 and s14['candidate_freeze_sha256']==s15['candidate_freeze_sha256'],'Stage14/15 mismatch')
    g=read_checked(f16,'confirmatory_global.csv',s16);p=read_checked(f16,'primary_paired.csv',s16)
    m=read_checked(f17,'paired_methods.csv',s17);c=read_checked(f18,'condition_statistics.csv',s18);r=read_checked(f18,'descriptor_correlations.csv',s18)
    old_c=read_checked(f17,'paired_conditions.csv',s17);need(c.shape==old_c.shape and list(c.columns)==list(old_c.columns),'Stage17/18 condition schema changed')
    for k in c.columns:
        if pd.api.types.is_numeric_dtype(c[k]): need(np.allclose(c[k],old_c[k],rtol=0,atol=1e-12,equal_nan=True),'Condition mismatch '+k)
        else: need(c[k].astype(str).equals(old_c[k].astype(str)),'Condition mismatch '+k)
    matched=read_checked(f14,'matched_global.csv',s14);eff=read_checked(f15,'efficiency_global.csv',s15)
    # Check identity of matched development datasets via per-dataset files.
    d14=read_checked(f14,'dtw_by_dataset.csv',s14);d15=read_checked(f15,'process_memory.csv',s15)
    need(set(d14.dataset)==set(d15.dataset)==set(s14['selected_datasets']),'Matched datasets differ')
    need(np.isclose(p.delta.mean(),s16['primary']['mean_delta'],rtol=0,atol=1e-12),'Primary changed')
    out=base/'19_figuras';files=render(out,g,p,m,c,r,matched,eff)
    summary=dict(stage='Publication outputs; no fitting, inference or new tests',verified=True,source_manifest=MANIFEST,models_fitted=0,series_read=0,figures=7,tables=8,primary=s16['primary'],output_sha256={n:sha(out/n) for n in files},notes=['Main figures: confirmatory 88 datasets.','Efficiency figure: matched eight development datasets at 50% missingness; not a confirmatory efficiency result.','Forest intervals unadjusted; colors use family Holm-adjusted p-values.','DTW-AROW independent reimplementation.'])
    (out/'figures_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2));print('Outputs:',out.resolve())

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));args=ap.parse_args();run(args.root)
