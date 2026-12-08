"""Stage 06: exploratory MiniRocket clean-training robustness pilot.
Official TRAIN fold 0 only for validation; no TEST or confirmatory signal reads.
Python 3.12, aeon 1.4.0. Keep codigo3.py and codigo5.py unchanged.
"""
import argparse, csv, hashlib, json, math, os, platform, statistics, sys, time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from codigo3 import read_train
from codigo5 import observed_masks, missing_count, MECHANISMS, need, sha, load, read_csv, write_csv
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

VERSION='1.0'; SEED=2026; FOLD=0; REPLICATE=0; RATES=(20,50,80)
METHODS=('zero','observed_mean','linear'); FEATURES=1008; ALPHA=1.0

def atomic_json(p,obj):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); t.replace(p)

def impute(values,mask,method):
    # Missing values are NaN at this boundary. No access to clean values.
    x=np.asarray(values,dtype=np.float64); m=np.asarray(mask,dtype=bool)
    need(x.ndim==m.ndim==1 and x.shape==m.shape and m.any(),'Invalid mask')
    need(np.isfinite(x[m]).all() and np.isnan(x[~m]).all(),'Invalid observed-only input')
    if method=='zero': y=np.where(m,x,0.)
    elif method=='observed_mean': y=np.where(m,x,x[m].mean())
    elif method=='linear':
        i=np.flatnonzero(m); y=np.interp(np.arange(len(x)),i,x[i])
    else: raise ValueError('Unknown imputer')
    need(np.array_equal(x[m],y[m]) and np.isfinite(y).all(),'Imputation altered observed values')
    return y.astype(np.float32)

def score(y,pred):
    return dict(accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro',labels=np.unique(y),zero_division=0)))

def transform(tr,x):
    a=np.asarray(tr.transform(x[:,None,:]),dtype=np.float32)
    need(a.shape==(len(x),FEATURES) and np.isfinite(a).all(),'Invalid feature matrix')
    return a

def smoke(factory):
    rng=np.random.default_rng(SEED); x=rng.normal(size=(12,40)).astype(np.float32); y=np.repeat(['a','b'],6)
    m=np.array([True,False,False,True]); v=np.array([2.,np.nan,np.nan,8.])
    for method,expected in [('zero',[2,0,0,8]),('observed_mean',[2,5,5,8]),('linear',[2,4,6,8])]:
        need(np.allclose(impute(v,m,method),expected),'Imputation self-test failed')
        need(np.allclose(impute(v,m,method)[m],v[m]),'Observed data changed')
    for mech in MECHANISMS:
        a=list(observed_masks(x[0].tolist(),'smoke','TRAIN',0,0,mech,RATES)); b=list(observed_masks(x[0].tolist(),'smoke','TRAIN',0,0,mech,RATES))
        need(a==b and all(k.bit_count()==40-missing_count(40,p) for p,k in a),'Mask self-test failed')
    tr=factory(); tr.fit(x[:,None,:]); f=transform(tr,x); scaler=StandardScaler(with_mean=False).fit(f); clf=RidgeClassifier(alpha=ALPHA,solver='lsqr').fit(scaler.transform(f),y)
    need(len(clf.predict(scaler.transform(f)))==12,'Classifier smoke test failed')
    print('Smoke test passed: mask counts, three imputers, transformer, scaler, classifier.',flush=True)

def dataset_run(name, signals, labels, fold_map, factory):
    X=np.asarray(signals,dtype=np.float32); y=np.asarray(labels); ids=np.arange(len(y)); val=np.asarray([fold_map[int(i)][1]==FOLD for i in ids]); train=~val
    need(train.any() and val.any() and set(y[train])==set(y[val]),f'{name}: invalid fold classes')
    tr=factory(); t=time.perf_counter(); tr.fit(X[train,None,:]); ftrain=transform(tr,X[train]); scaler=StandardScaler(with_mean=False).fit(ftrain); clf=RidgeClassifier(alpha=ALPHA,solver='lsqr').fit(scaler.transform(ftrain),y[train]); fit_s=time.perf_counter()-t
    xv=X[val]; yv=y[val]; indices=ids[val]; t=time.perf_counter(); clean=transform(tr,xv); pred=clf.predict(scaler.transform(clean)); clean_seconds=time.perf_counter()-t; base=score(yv,pred)
    common=dict(dataset=name,validation_fold=FOLD,n_fit=int(train.sum()),n_validation=int(val.sum()),series_length=X.shape[1],n_features=FEATURES,fit_seconds=fit_s)
    rows=[dict(**common,mechanism='clean',requested_pct=0,realized_pct=0.,imputer='none',mask_sha256='',**base,accuracy_drop=0.,balanced_accuracy_drop=0.,macro_f1_drop=0.,feature_mae=0.,prediction_agreement=1.,transform_predict_seconds=clean_seconds)]
    for mech in MECHANISMS:
        # Generate masks from original float64 values, exactly as stage 05.
        generated=[dict(observed_masks(signals[int(i)],name,'TRAIN',int(i),REPLICATE,mech,RATES)) for i in indices]
        for pct in RATES:
            masks=[d[pct] for d in generated]; md=hashlib.sha256(); n=X.shape[1]
            observed=np.empty(xv.shape,dtype=np.float64); flags=np.empty(xv.shape,dtype=bool)
            for k,(i,m) in enumerate(zip(indices,masks)):
                need(m.bit_count()==n-missing_count(n,pct),'Wrong number of missing samples')
                md.update(json.dumps([name,int(i),REPLICATE,mech,pct,hex(m)],separators=(',',':')).encode()+b'\n')
                flags[k]=[(m>>j)&1 for j in range(n)]; observed[k]=np.where(flags[k],signals[int(i)],np.nan)
            for method in METHODS:
                xx=np.stack([impute(v,m,method) for v,m in zip(observed,flags)])
                t=time.perf_counter(); f=transform(tr,xx); pp=clf.predict(scaler.transform(f)); elapsed=time.perf_counter()-t; s=score(yv,pp)
                rows.append(dict(**common,mechanism=mech,requested_pct=pct,realized_pct=100*float((~flags).mean()),imputer=method,mask_sha256=md.hexdigest(),**s,**{k+'_drop':base[k]-s[k] for k in base},feature_mae=float(np.abs(f-clean).mean()),prediction_agreement=float(np.mean(pp==pred)),transform_predict_seconds=elapsed))
    return rows

def verify(root):
    p=root/'resultados/04_protocolo'; m=root/'resultados/05_mascaras'; b=root/'resultados/02_benchmark'; c=root/'resultados/03_caracterizacion'; zp=root/'Univariate2018_ts.zip'
    ps=load(p/'protocol_summary.json'); ms=load(m/'mask_audit_summary.json'); bs=load(b/'benchmark_verification.json'); cs=load(c/'characterization_summary.json')
    for obj,key in [(ps,'protocol_verified'),(ms,'mask_audit_verified'),(bs,'benchmark_verified'),(cs,'characterization_verified')]: need(obj[key] and not obj['issues'],f'Previous stage failed: {key}')
    need(sha(zp)==ps['archive_sha256']==ms['archive_sha256']==bs['archive_sha256']==cs['archive_sha256'],'Archive hash mismatch')
    need(sha(p/'protocol_summary.json')==ms['protocol_summary_sha256'],'Protocol hash mismatch')
    need(sha(root/'codigo5.py')==ms['script_sha256'],'Mask generator changed')
    need(sha(b/'benchmark_112.csv')==ps['benchmark_csv_sha256'],'Benchmark changed')
    for folder,obj in [(p,ps),(m,ms),(c,cs)]:
        for f,h in obj['output_sha256'].items(): need(sha(folder/f)==h,f'Changed input: {f}')
    dev=read_csv(p/'development_24.csv'); names={r['dataset'] for r in dev}; need(len(dev)==len(names)==24 and names==set(ps['development_datasets']),'Invalid development membership')
    folds=defaultdict(dict)
    for r in read_csv(p/'development_cv_folds.csv'):
        name=r['dataset']; i=int(r['train_index']); f=int(r['validation_fold']); need(name in names and i not in folds[name] and 0<=f<5,'Invalid fold'); folds[name][i]=(r['label'],f)
    need(sum(map(len,folds.values()))==ps['development_train'],'Wrong number of fold rows')
    return zp,dev,folds,ps,ms

def run(root,factory,environment):
    zp,dev,folds,ps,ms=verify(root); out=root/'resultados/06_minirocket_piloto'; out.mkdir(parents=True,exist_ok=True)
    config=dict(version=VERSION,script_sha256=sha(Path(__file__)),reader_sha256=sha(root/'codigo3.py'),mask_script_sha256=ms['script_sha256'],protocol_sha256=ms['protocol_summary_sha256'],archive_sha256=ps['archive_sha256'],environment=environment,seed=SEED,validation_fold=FOLD,replicate=REPLICATE,rates_pct=RATES,mechanisms=MECHANISMS,imputers=METHODS,n_features=FEATURES,alpha=ALPHA,scaling='StandardScaler(with_mean=False) fitted only on clean fold training features',normalization='none on raw series',training='clean official TRAIN excluding validation fold 0',purpose='exploratory pilot, not final benchmark')
    # Convert tuples for JSON roundtrip equality.
    config=json.loads(json.dumps(config)); cp=out/'pilot_config.json'; marker=out/'pilot_summary.json'
    if cp.exists(): need(load(cp)==config,'Pilot config changed; refusing to mix runs')
    else: atomic_json(cp,config)
    if marker.exists():
        old=load(marker); need(old['pilot_verified'] and old['config_sha256']==sha(cp),'Existing summary conflict')
        for f,h in old['output_sha256'].items(): need(sha(out/f)==h,f'Output changed: {f}')
        print(json.dumps(old,indent=2));return
    allrows=[]; read_count=0; nvalid=0; checkpoints=out/'checkpoints';checkpoints.mkdir(exist_ok=True)
    with ZipFile(zp) as z:
        entries=defaultdict(list)
        for e in z.infolist():
            base=PurePosixPath(e.filename).name
            if base.lower().endswith('_train.ts') and '__MACOSX' not in PurePosixPath(e.filename).parts: entries[base[:-9]].append(e)
        for j,r in enumerate(sorted(dev,key=lambda x:x['dataset']),1):
            name=r['dataset']; n=int(r['n_train']); length=int(r['series_length']); need(len(entries[name])==1 and set(folds[name])==set(range(n)),f'{name}: missing TRAIN or folds')
            ck=checkpoints/(name+'.json')
            if ck.exists():
                saved=load(ck); need(saved['config_sha256']==sha(cp),'Checkpoint mismatch'); rows=saved['rows']; print(f'[{j}/24] {name}: verified checkpoint reused',flush=True)
            else:
                data=list(read_train(z,entries[name][0],length)); need(len(data)==n and all(y==folds[name][i][0] for i,(_,y) in enumerate(data)),f'{name}: label/count mismatch'); read_count+=n
                rows=dataset_run(name,[x for x,_ in data],[y for _,y in data],folds[name],factory); atomic_json(ck,dict(config_sha256=sha(cp),rows=rows)); print(f'[{j}/24] {name}: clean balanced accuracy {rows[0]["balanced_accuracy"]:.4f}',flush=True)
            need(len(rows)==1+len(MECHANISMS)*len(RATES)*len(METHODS) and all(a['dataset']==name for a in rows),'Incomplete dataset results'); allrows.extend(rows);nvalid+=int(rows[0]['n_validation'])
    grouped=defaultdict(list)
    for r in allrows: grouped[r['mechanism'],r['requested_pct'],r['imputer']].append(r)
    metrics=('accuracy','balanced_accuracy','macro_f1','accuracy_drop','balanced_accuracy_drop','macro_f1_drop','feature_mae','prediction_agreement')
    summary=[]
    for (mech,pct,method),rr in sorted(grouped.items()):
        need(len(rr)==24,'Missing dataset-condition pair')
        summary.append(dict(mechanism=mech,requested_pct=pct,imputer=method,n_datasets=24,**{k:statistics.fmean(float(x[k]) for x in rr) for k in metrics}))
    write_csv(out/'pilot_by_dataset.csv',allrows);write_csv(out/'pilot_global.csv',summary)
    result=dict(script_version=VERSION,config_sha256=sha(cp),pilot_verified=True,issues=[],development_datasets=24,development_train_total=ps['development_train'],development_train_read_this_run=read_count,validation_series=nvalid,confirmatory_series_read=0,test_series_read=0,rows=len(allrows),clean_global=[r for r in summary if r['requested_pct']==0],global_at_50pct=[r for r in summary if r['requested_pct']==50],output_sha256={f:sha(out/f) for f in ('pilot_config.json','pilot_by_dataset.csv','pilot_global.csv')})
    atomic_json(marker,result); print(json.dumps(result,indent=2)); print('Outputs:',out.resolve())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--self-test',action='store_true');p.add_argument('--jobs',type=int,default=2);a=p.parse_args()
    try:
        need(a.jobs>=1,'jobs must be positive')
        import aeon, numba, scipy
        from aeon.transformations.collection.convolution_based import MiniRocket
        need(aeon.__version__=='1.4.0','Install pinned aeon==1.4.0')
        factory=lambda:MiniRocket(n_kernels=FEATURES,max_dilations_per_kernel=32,n_jobs=a.jobs,random_state=SEED)
        smoke(factory)
        if not a.self_test: run(a.root, factory,dict(python=platform.python_version(),platform=platform.platform(),aeon=aeon.__version__,numpy=np.__version__,sklearn=sklearn.__version__,numba=numba.__version__,scipy=scipy.__version__,jobs=a.jobs))
    except (ImportError,OSError,ValueError,KeyError,ArithmeticError) as e: p.exit(1,f'ERROR: {e}\nStage 06 did not complete. Previous verified stages unchanged.\n')
if __name__=='__main__':main()
