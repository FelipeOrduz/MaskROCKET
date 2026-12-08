"""Stage 18: exploratory heterogeneity of frozen MaskROCKET results.
CSV/JSON only. No fitting, inference, archive access or new missingness.
The unit is the dataset; family-level correlations are descriptive sensitivity.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

MANIFEST = '8641cf3e24f0c5a2bdf5fd76453c5a02e7a7e37f7a94ed0708a6dd2f554d4a74'
FEATURES = ('series_length', 'n_train', 'n_classes', 'imbalance_ratio',
            'lag1_autocorrelation_median', 'normalized_roughness_median')

def need(ok, msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))

def checked(folder, name, hashes):
    p = folder / name
    need(sha(p) == hashes[name], 'Hash mismatch: ' + str(p))
    return p

def rho(x, y):
    a = pd.Series(np.asarray(x)).rank(method='average').to_numpy(float)
    b = pd.Series(np.asarray(y)).rank(method='average').to_numpy(float)
    if np.std(a) == 0 or np.std(b) == 0: return None
    return float(np.corrcoef(a, b)[0, 1])

def describe(g):
    d = g.delta.to_numpy(float)
    return dict(n_datasets=len(d), n_families=int(g.family.nunique()),
                mean_delta=float(d.mean()), median_delta=float(np.median(d)),
                wins=int((d > 1e-12).sum()), ties=int((abs(d) <= 1e-12).sum()),
                losses=int((d < -1e-12).sum()))

def analyze(pairs, meta):
    need(pairs.dataset.is_unique and meta.dataset.is_unique, 'Duplicate dataset')
    need(set(pairs.dataset) == set(meta.dataset), 'Membership mismatch')
    z = pairs.merge(meta[['dataset','family',*FEATURES]], on=['dataset','family'], validate='one_to_one')
    need(len(z) == len(pairs), 'Family mismatch')
    need(np.isfinite(z[['delta','gap_weighted','official_linear',*FEATURES]].to_numpy(float)).all(), 'Nonfinite data')
    need(np.allclose(z.delta,z.gap_weighted-z.official_linear,atol=1e-12,rtol=0), 'Delta mismatch')
    z = z.sort_values('dataset').reset_index(drop=True)
    fg = z.groupby('family',sort=True)[['delta',*FEATURES]].median()
    assoc=[]; groups=[]
    for col in FEATURES:
        # Fixed descriptive median split, ties are retained together, not forced apart.
        cut=float(z[col].median())
        assoc.append(dict(descriptor=col, n_datasets=len(z), n_families=len(fg),
                          spearman_dataset=rho(z[col],z.delta),
                          spearman_family_medians=rho(fg[col],fg.delta),median_cut=cut))
        for label, mask in [('at_or_below_median',z[col]<=cut),('above_median',z[col]>cut)]:
            if mask.any(): groups.append(dict(descriptor=col,group=label,median_cut=cut,**describe(z[mask])))
    families=[dict(family=f,**describe(g)) for f,g in z.groupby('family',sort=True)]
    fam=pd.DataFrame(families)
    total=z.delta.sum()
    if (fam.n_datasets<len(z)).all():
        fam['leave_family_out_delta']=(total-fam.n_datasets*fam.mean_delta)/(len(z)-fam.n_datasets)
    return z, pd.DataFrame(assoc),pd.DataFrame(groups),fam

def run(root):
    base=root/'resultados'; s16=base/'16_confirmatorio'; s17=base/'17_estadistica'; s04=base/'04_protocolo'
    a=load(s16/'confirmatory_summary.json'); b=load(s17/'statistics_summary.json'); c=load(s04/'protocol_summary.json')
    need(a['confirmatory_verified'] and not a['issues'] and a['config_sha256']==MANIFEST and a['rows']==43188,'Stage16 verification failed')
    need(b['verified'] and b['source_manifest']==MANIFEST and b['primary']==a['primary'],'Stage17 verification failed')
    cfg=load(checked(s16,'confirmatory_config.json',a['output_sha256']))
    need(sha(s04/'protocol_summary.json')==cfg['protocol_sha256'] and c['protocol_verified'] and not c['issues'],'Stage04 verification failed')
    pairs=pd.read_csv(checked(s16,'primary_paired.csv',a['output_sha256']))
    meta=pd.read_csv(checked(s04,'confirmatory_88.csv',c['output_sha256']))
    cond=pd.read_csv(checked(s17,'paired_conditions.csv',b['output_sha256']))
    need(len(pairs)==88 and pairs.family.nunique()==47 and len(meta)==88 and meta.role.eq('confirmatory').all(),'Unexpected dataset/family count')
    need(len(cond)==16 and not cond.duplicated(['mechanism','requested_pct']).any(),'Invalid paired conditions')
    need(set(cond.mechanism)=={'random','block','intermittent','value_dependent'} and set(cond.requested_pct.astype(str))=={'mean','20','50','80'},'Unexpected conditions')
    need(np.isfinite(cond[['mean_delta','p_family_holm','family_ci_low','family_ci_high']].to_numpy(float)).all(),'Invalid condition statistics')
    z,r,g,f=analyze(pairs,meta)
    need(np.isclose(z.delta.mean(),a['primary']['mean_delta'],rtol=0,atol=1e-12),'Primary effect changed')
    need(np.allclose([f.leave_family_out_delta.min(),f.leave_family_out_delta.max()],b['family_leave_out_range'],rtol=0,atol=1e-12),'Family sensitivity changed')
    out=base/'18_heterogeneidad';out.mkdir(parents=True,exist_ok=True)
    tables={'dataset_descriptors_deltas.csv':z,'descriptor_correlations.csv':r,'descriptor_median_groups.csv':g,'family_effects.csv':f,'condition_statistics.csv':cond}
    for name,df in tables.items(): df.to_csv(out/name,index=False,encoding='utf-8-sig')
    def records(df): return json.loads(df.to_json(orient='records',double_precision=15))
    cc=cond[['mechanism','requested_pct','mean_delta','family_ci_low','family_ci_high','p_family_holm','wins','losses']]
    summary=dict(stage='exploratory post-confirmatory heterogeneity; primary and frozen algorithm unchanged',verified=True,source_manifest=MANIFEST,n_datasets=len(z),n_families=int(z.family.nunique()),models_fitted=0,series_read=0,primary_mean_delta=float(z.delta.mean()),descriptors=list(FEATURES),correlation_policy='Spearman descriptive only; no causal inference or significance claims; family medians equally weighted in sensitivity; median splits exploratory; no new missingness mechanisms tested',descriptor_correlations=records(r),condition_statistics=records(cc),top5=records(z.nlargest(5,'delta')[['dataset','family','delta']]),bottom5=records(z.nsmallest(5,'delta')[['dataset','family','delta']]),output_sha256={n:sha(out/n) for n in tables})
    (out/'heterogeneity_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,allow_nan=False));print('Outputs:',out.resolve())

def self_test():
    p=pd.DataFrame(dict(dataset=['a','b','c','d'],family=['f','f','g','h'],official_linear=[.5]*4,gap_weighted=[.4,.5,.6,.7],delta=[-.1,0,.1,.2]))
    m=p[['dataset','family']].copy()
    for k in FEATURES: m[k]=[1.,2.,3.,4.]
    m['n_classes']=2
    z,r,g,f=analyze(p,m)
    need(len(z)==4 and len(f)==3 and len(r)==6,'Aggregation failed')
    need(np.isclose(r.loc[r.descriptor=='series_length','spearman_dataset'].iloc[0],1),'Correlation failed')
    need(pd.isna(r.loc[r.descriptor=='n_classes','spearman_dataset'].iloc[0]),'Constant descriptor failed')
    need(describe(z)['wins']==2 and describe(z)['ties']==1,'Tie handling failed')
    need(np.isclose(f.loc[f.family=='f','leave_family_out_delta'].iloc[0],.15),'Family exclusion failed')
    try: analyze(p,m.assign(family='bad'))
    except ValueError: pass
    else: raise AssertionError('Family mismatch not detected')
    print('Local tests passed: correlation, constant descriptors, median groups, family exclusion and integrity rejection.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:self_test()
    else:run(a.root)
