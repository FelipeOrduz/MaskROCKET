"""Secondary, post-confirmatory statistics; reads stage16 CSVs only. No model fitting."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

SEED=2026
METHODS=['gap_weighted','official_linear','support_valid','support_weighted','rocket_1000_linear','minirocket_9996_linear','multirocket_1008_linear','catch24_linear']
MECH=['random','block','intermittent','value_dependent']
RATES=[20,50,80]
MANIFEST='8641cf3e24f0c5a2bdf5fd76453c5a02e7a7e37f7a94ed0708a6dd2f554d4a74'

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def paired(delta,family,seed=SEED):
    d=np.asarray(delta,float); f=np.asarray(family); names,idx=np.unique(f,return_inverse=True)
    sums=np.bincount(idx,weights=d); sizes=np.bincount(idx); rng=np.random.default_rng(seed)
    def test(x):
        obs=abs(x.sum()); count=0
        for _ in range(100):
            signs=rng.integers(0,2,(1000,len(x)),dtype=np.int8)*2-1
            count+=int((abs(np.einsum('ij,j->i',signs,x))>=obs-1e-12).sum())
        return (count+1)/100001
    p=test(d); pf=test(sums)
    b=d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1)
    i=rng.integers(0,len(sums),(10000,len(sums))); bf=sums[i].sum(axis=1)/sizes[i].sum(axis=1)
    lo,hi=np.quantile(b,[.025,.975]); lf,hf=np.quantile(bf,[.025,.975])
    return dict(n_datasets=len(d),n_families=len(names),mean_delta=float(d.mean()),median_delta=float(np.median(d)),wins=int((d>1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),losses=int((d< -1e-12).sum()),ci_low=float(lo),ci_high=float(hi),family_ci_low=float(lf),family_ci_high=float(hf),p_dataset=p,p_family=pf)

def table(d, pairs):
    require(not d.duplicated(['dataset','method','mechanism','requested_pct']).any(),'Duplicate dataset cells')
    a=d[d.method.isin(METHODS)].copy()
    require(set(a.dataset)==set(pairs.dataset) and len(pairs)==88 and pairs.dataset.is_unique,'Dataset mismatch')
    require(len(a)==88*8*13,'Wrong core row count')
    require(set(zip(a.mechanism,a.requested_pct))=={('clean',0)}|{(m,p) for m in MECH for p in RATES},'Unexpected conditions')
    require(a.groupby(['dataset','method']).size().eq(13).all(),'Missing conditions')
    require(a.groupby('dataset').family.nunique().eq(1).all(),'Family mismatch')
    require(a.set_index('dataset').family.eq(a.set_index('dataset').index.map(pairs.set_index('dataset').family)).all(),'Family labels changed')
    for k in ['macro_f1','accuracy','balanced_accuracy']:
        require(np.isfinite(a[k]).all() and a[k].between(0,1).all(),'Invalid '+k)
    f=pairs.set_index('dataset').family.sort_index(); missing=a[a.requested_pct>0]
    w=missing.groupby(['dataset','method']).macro_f1.mean().unstack().reindex(f.index)
    pp=pairs.set_index('dataset').reindex(f.index)
    for k in ['official_linear','gap_weighted']:
        require(np.allclose(w[k],pp[k],atol=1e-12,rtol=0),'Primary data mismatch '+k)
    require(np.allclose(w.gap_weighted-w.official_linear,pp.delta,atol=1e-12,rtol=0),'Primary delta mismatch')
    clean=a[a.requested_pct==0].pivot(index='dataset',columns='method',values='macro_f1')
    require(np.allclose(clean.gap_weighted,clean.official_linear,atol=1e-12,rtol=0),'Clean macro-F1 mismatch')
    comparisons=[]
    for k in METHODS[1:]:
        comparisons.append(dict(comparator=k,**paired(w.gap_weighted-w[k],f)))
    c=pd.DataFrame(comparisons)
    for col in ['p_dataset','p_family']: c[col+'_holm_7']=holm(c[col])
    conditions=[]
    for m in MECH:
        for rate in [None]+RATES:
            z=missing[missing.mechanism==m]
            if rate is not None:z=z[z.requested_pct==rate]
            v=z.groupby(['dataset','method']).macro_f1.mean().unstack().reindex(f.index)
            conditions.append(dict(mechanism=m,requested_pct='mean' if rate is None else rate,baseline=float(v.official_linear.mean()),proposed=float(v.gap_weighted.mean()),**paired(v.gap_weighted-v.official_linear,f)))
    t=pd.DataFrame(conditions)
    # Separate Holm families: four mechanism averages and twelve individual conditions.
    for col in ['p_dataset','p_family']:
        for mask in [t.requested_pct.eq('mean'),t.requested_pct.ne('mean')]:t.loc[mask,col+'_holm']=holm(t.loc[mask,col])
    ff=pp.groupby('family').delta.agg(['size','mean','sum']).reset_index()
    ff['leave_family_out_delta']=(pp.delta.sum()-ff['sum'])/(len(pp)-ff['size'])
    return c,t,ff

def run(root):
    src=root/'resultados'/'16_confirmatorio'; out=root/'resultados'/'17_estadistica'
    s=json.loads((src/'confirmatory_summary.json').read_text(encoding='utf-8'))
    require(s['confirmatory_verified'] and not s['issues'] and s['config_sha256']==MANIFEST and s['rows']==43188,'Unexpected confirmatory summary')
    names=['confirmatory_config.json','confirmatory_by_dataset.csv','confirmatory_global.csv','primary_paired.csv']
    for n in names: require(sha(src/n)==s['output_sha256'][n],'Hash mismatch: '+n)
    d=pd.read_csv(src/names[1]); g=pd.read_csv(src/names[2]); p=pd.read_csv(src/names[3]);
    # Validate global values against the underlying dataset means for all 88.
    a=d[d.method.isin(METHODS)].groupby(['method','mechanism','requested_pct'])[['macro_f1','accuracy','balanced_accuracy']].mean().sort_index()
    b=g[g.scope=='all88'].set_index(['method','mechanism','requested_pct'])[a.columns].sort_index()
    require(a.index.equals(b.index) and np.allclose(a,b,rtol=0,atol=1e-12),'Global data mismatch')
    c,t,f=table(d,p)
    prim=c[c.comparator=='official_linear'].iloc[0]
    require(np.isclose(prim.mean_delta,s['primary']['mean_delta'],rtol=0,atol=1e-12) and prim.wins==s['primary']['wins'] and prim.losses==s['primary']['losses'],'Primary inference mismatch')
    out.mkdir(parents=True,exist_ok=True)
    c.to_csv(out/'paired_methods.csv',index=False); t.to_csv(out/'paired_conditions.csv',index=False); f.to_csv(out/'family_sensitivity.csv',index=False)
    p.sort_values('delta',ascending=False).to_csv(out/'dataset_deltas.csv',index=False)
    logs={}
    for n in ['variance_recovery.jsonl','gap_parity_recovery.jsonl']:
        path=src/n
        if path.exists():
            events=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
            counts=pd.Series([e.get('event') for e in events]).value_counts().to_dict()
            logs[n]=dict(sha256=sha(path),event_counts={str(k):int(v) for k,v in counts.items()},affected_datasets=sorted({e['dataset'] for e in events if 'dataset' in e}),prediction_differences=sum(int(e.get('prediction_differences',0)) for e in events))
        else: logs[n]={'available':False}
    summary=dict(stage='secondary post-confirmatory analysis; primary stage16 unchanged',verified=True,source_manifest=MANIFEST,primary=s['primary'],paired_methods=c.to_dict('records'),family_leave_out_range=[float(f.leave_family_out_delta.min()),float(f.leave_family_out_delta.max())],recovery_logs=logs,output_sha256={n:sha(out/n) for n in ['paired_methods.csv','paired_conditions.csv','family_sensitivity.csv','dataset_deltas.csv']})
    (out/'statistics_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2));print('Outputs:',out.resolve())

def self_test():
    require(np.allclose(holm([.03,.01,.04]),[.06,.03,.06]),'Holm test')
    q=paired([.1,.1,.1,.1],['a','a','b','c']);require(q['wins']==4 and np.isclose(q['mean_delta'],.1) and np.isclose(q['family_ci_low'],.1),'Paired test')
    q=paired([0,0,0],['a','b','b']);require(q['ties']==3 and q['p_family']==1,'Zero test')
    print('Local tests passed: Holm correction, paired bootstrap, clustered sign-flip and ties.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:self_test()
    else:run(a.root)
