"""Stage 13: development-only comparison with CPU-friendly aeon classifiers.
No changes to frozen MaskROCKET. Fold 0, same clean training data and exact stage-10 masks.
External models are explicitly configured; no claim of exhaustive ITSC comparison.
Revision 1.1: replace QUANT (optional PyTorch dependency) with Catch22Classifier
(catch24=True, native aeon implementation, no pycatch22). This change is
resource-driven and is made before any stage-13 results are obtained.
"""
import argparse, hashlib, json, statistics, time, platform
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
import numba
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from codigo3 import read_train
from codigo5 import need, sha, load, read_csv, write_csv, observed_masks, missing_count, MECHANISMS
from codigo6 import score, atomic_json
from codigo10 import factory, official_transform
from codigo12 import lineage, interpolate, transform_gap

VERSION='1.1'; SEED=2026; JOBS=2; RATES=(20,50,80)
CONDITIONS=[('clean',0)]+[(m,p) for m in MECHANISMS for p in RATES]
METHODS=('official_linear','gap_weighted','minirocket_9996_linear','rocket_1000_linear','multirocket_1008_linear','catch24_linear')
METRICS=('accuracy','balanced_accuracy','macro_f1')

def make_external(method):
    from aeon.classification.convolution_based import RocketClassifier, MultiRocketClassifier
    from aeon.classification.feature_based import Catch22Classifier
    from aeon.transformations.collection.convolution_based import MiniRocket
    if method=='minirocket_9996_linear':
        return MiniRocket(n_kernels=9996,max_dilations_per_kernel=32,n_jobs=JOBS,random_state=SEED)
    if method=='rocket_1000_linear':
        return RocketClassifier(n_kernels=1000,n_jobs=JOBS,random_state=SEED)
    if method=='multirocket_1008_linear':
        return MultiRocketClassifier(n_kernels=1008,max_dilations_per_kernel=32,n_features_per_kernel=4,n_jobs=JOBS,random_state=SEED)
    if method=='catch24_linear':return Catch22Classifier(catch24=True,use_pycatch22=False,random_state=SEED,n_jobs=JOBS)
    raise ValueError('Unknown external method')

def linear_model(f,y):
    sc=StandardScaler(with_mean=False).fit(f)
    clf=RidgeClassifier(alpha=1.,solver='lsqr').fit(sc.transform(f),y)
    return sc,clf

def large_transform(tr,x):
    f=np.asarray(tr.transform(x[:,None,:]),dtype=np.float32)
    need(f.shape==(len(x),9996) and np.isfinite(f).all(),'Unexpected MiniRocket 9996 feature shape')
    return f

def masks(signals,idx,name,mech,pct):
    x=np.asarray([signals[int(i)] for i in idx],dtype=np.float64)
    if pct==0:return np.ones(x.shape,bool),''
    m=np.empty(x.shape,bool);h=hashlib.sha256();n=x.shape[1]
    for j,i in enumerate(idx):
        bits=dict(observed_masks(signals[int(i)],name,'TRAIN',int(i),0,mech,(pct,)))[pct]
        need(bits.bit_count()==n-missing_count(n,pct),'Mask count mismatch')
        h.update(json.dumps([name,int(i),0,mech,pct,hex(bits)],separators=(',',':')).encode()+b'\n')
        m[j]=[(bits>>k)&1 for k in range(n)]
    return m,h.hexdigest()

def historical(rows):
    result={}
    for r in rows:
        if int(r['fold'])!=0 or r['method'] not in METHODS[:2]:continue
        key=(r['dataset'],r['mechanism'],int(r['requested_pct']),r['method'])
        need(key not in result,'Duplicate stage 10 row');result[key]=r
    return result

def compare(row,old):
    need(row['mask_sha256']==old['mask_sha256'],'Historical mask mismatch')
    need(row['n_validation']==int(old['n_validation']),'Historical validation size mismatch')
    err=max(abs(row[k]-float(old[k])) for k in METRICS)
    need(err<=1e-10,f'Historical metric mismatch {row["dataset"]} {row["method"]} {row["mechanism"]} {row["requested_pct"]}: {err}')
    return err

def method_run(method,name,signals,labels,foldmap,old):
    x=np.asarray(signals,np.float64);y=np.asarray(labels);val=np.asarray([foldmap[i][1]==0 for i in range(len(y))]);idx=np.flatnonzero(val)
    need(val.any() and (~val).any() and set(y[val])==set(y[~val]),'Invalid fold')
    xt=x[~val].astype(np.float32);xv=x[val];yt=y[~val];yv=y[val];t=time.perf_counter()
    if method in METHODS[:2]:
        tr=factory(JOBS);tr.fit(xt[:,None,:]);sc,clf=linear_model(official_transform(tr,xt),yt)
        def predict(l,u):
            f=transform_gap(tr,l,u) if method=='gap_weighted' else official_transform(tr,l)
            return clf.predict(sc.transform(f))
    elif method==METHODS[2]:
        tr=make_external(method);tr.fit(xt[:,None,:]);sc,clf=linear_model(large_transform(tr,xt),yt)
        def predict(l,u):return clf.predict(sc.transform(large_transform(tr,l)))
    else:
        clf=make_external(method);clf.fit(xt[:,None,:],yt)
        def predict(l,u):return clf.predict(l[:,None,:])
    fit_seconds=time.perf_counter()-t;rows=[];base=None
    for mech,pct in CONDITIONS:
        m,h=masks(signals,idx,name,mech,pct)
        # Independent of method: check against frozen stage-10 mask even for external classifiers.
        if old is not None:need(h==old[name,mech,pct,'official_linear']['mask_sha256'],'Stage 10 mask mismatch')
        v=np.where(m,xv,np.nan);t=time.perf_counter();l,u=interpolate(v,m,method=='gap_weighted');pred=np.asarray(predict(l,u));seconds=time.perf_counter()-t
        need(pred.shape==yv.shape and set(pred)<=set(yt),'Invalid predictions')
        s=score(yv,pred)
        if pct==0:base=s
        row=dict(dataset=name,fold=0,method=method,mechanism=mech,requested_pct=pct,realized_pct=100*float((~m).mean()),n_fit=len(yt),n_validation=len(yv),series_length=x.shape[1],mask_sha256=h,**s,macro_f1_drop=base['macro_f1']-s['macro_f1'],fit_seconds=fit_seconds,predict_batch_seconds=seconds,stage10_metric_delta='')
        if old is not None and method in METHODS[:2]:row['stage10_metric_delta']=compare(row,old[name,mech,pct,method])
        rows.append(row)
    return rows

def summarize(rows,n_datasets):
    g=defaultdict(list)
    for r in rows:g[r['method'],r['mechanism'],r['requested_pct']].append(r)
    out=[]
    for (k,m,p),rr in sorted(g.items()):
        need(len(rr)==n_datasets and len({r['dataset'] for r in rr})==n_datasets,'Incomplete group')
        out.append(dict(method=k,mechanism=m,requested_pct=p,n_datasets=n_datasets,**{a:statistics.fmean(float(r[a]) for r in rr) for a in (*METRICS,'macro_f1_drop')}))
    need(len(out)==len(METHODS)*len(CONDITIONS),'Incomplete summary')
    rank=[]
    for k in METHODS:
        rr=[r for r in out if r['method']==k and r['requested_pct']>0];need(len(rr)==12,'Missing condition')
        rank.append(dict(method=k,mean_macro_f1=statistics.fmean(r['macro_f1'] for r in rr),mean_balanced_accuracy=statistics.fmean(r['balanced_accuracy'] for r in rr)))
    return out,sorted(rank,key=lambda r:-r['mean_macro_f1'])

def local_test():
    x=np.arange(37,dtype=float);sig=[x.tolist(),(x*x).tolist()];idx=np.array([0,1]);
    for m,p in CONDITIONS:
        a,h=masks(sig,idx,'synthetic',m,p);b,j=masks(sig,idx,'synthetic',m,p);need(np.array_equal(a,b) and h==j and (~a).sum()==2*missing_count(37,p),'Mask reproducibility')
        l,u=interpolate(np.where(a,np.array(sig),np.nan),a,True);need(np.isfinite(l).all() and np.isfinite(u).all() and np.all(u[a]==0),'Invalid imputation')
    rows=[dict(dataset='synthetic',method=k,mechanism=m,requested_pct=p,accuracy=.6,balanced_accuracy=.5,macro_f1=.4,macro_f1_drop=0.) for k in METHODS for m,p in CONDITIONS]
    s,r=summarize(rows,1);need(len(s)==78 and len(r)==6,'Summary test failed')
    row=dict(dataset='synthetic',method='official_linear',mechanism='clean',requested_pct=0,mask_sha256='a',n_validation=2,accuracy=.5,balanced_accuracy=.5,macro_f1=.5);need(compare(row,row)==0,'Historical metric test failed')
    print('Local tests passed: masks, observed-only interpolation, historical checks and aggregation.',flush=True)

def self_test():
    local_test();rng=np.random.default_rng(SEED);x=rng.normal(size=(20,40));y=['a','b']*10;folds={i:(y[i],i//4) for i in range(20)}
    for method in METHODS:
        rr=method_run(method,'synthetic',x.tolist(),y,folds,None);need(len(rr)==13,'Incomplete smoke test');print('Smoke test passed:',method,flush=True)
    # Test the shortest length from UCR112 with external methods as well.
    x=x[:,:15]
    for method in METHODS[2:]:
        rr=method_run(method,'synthetic_short',x.tolist(),y,folds,None);need(len(rr)==13,'Short series test failed');print('Short series test passed:',method,flush=True)

def run(root):
    zp,dev,folds,ps,f,fh=lineage(root);base=root/'resultados';p12=base/'12_eficiencia';p10=base/'10_official_pooling';s12=load(p12/'efficiency_summary.json')
    need(s12['efficiency_verified'] and not s12['issues'] and s12['exact_gap_feature_parity'] and s12['candidate_freeze_sha256']==fh,'Unverified stage 12')
    for fn,h in s12['output_sha256'].items():need(sha(p12/fn)==h,'Changed stage 12 file '+fn)
    c12=load(p12/'efficiency_config.json');need(c12['script_sha256']==sha(root/'codigo12.py'),'Stage 12 script changed')
    old=historical(read_csv(p10/'official_by_fold.csv'));need(len(old)==24*13*2,'Unexpected stage 10 historical rows')
    s10=load(p10/'official_summary.json');need(sha(p10/'official_by_fold.csv')==s10['output_sha256']['official_by_fold.csv'],'Stage 10 results changed')
    out=base/'13_comparadores';out.mkdir(exist_ok=True);ck=out/'checkpoints';ck.mkdir(exist_ok=True)
    cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),freeze_sha256=fh,stage12_summary_sha256=sha(p12/'efficiency_summary.json'),stage10_by_fold_sha256=sha(p10/'official_by_fold.csv'),archive_sha256=ps['archive_sha256'],seed=SEED,threads=JOBS,fold=0,replicate=0,methods=list(METHODS),conditions=[list(c) for c in CONDITIONS],training='clean development TRAIN excluding validation fold 0',external_parameters={k:repr(make_external(k)) for k in METHODS[2:]},comparator_revision='QUANT replaced by native Catch22 with catch24=True before stage-13 evaluation because PyTorch is not installed; resource-driven, not based on predictive results',python=platform.python_version(),scope='development-only resource-conscious comparison; no TEST or confirmatory data; native external classifier defaults except stated kernel budgets and seed/jobs')
    cp=out/'comparators_config.json';marker=out/'comparators_summary.json'
    if cp.exists():need(load(cp)==cfg,'Stage 13 config changed')
    else:atomic_json(cp,cfg)
    if marker.exists():
        s=load(marker);need(s['config_sha256']==sha(cp),'Existing summary mismatch')
        for fn,h in s['output_sha256'].items():need(sha(out/fn)==h,'Changed output '+fn)
        print(json.dumps(s,indent=2));return
    allrows=[];read=0
    with ZipFile(zp) as z:
        entries=defaultdict(list)
        for e in z.infolist():
            n=PurePosixPath(e.filename).name
            if n.lower().endswith('_train.ts') and '__MACOSX' not in PurePosixPath(e.filename).parts:entries[n[:-9]].append(e)
        for j,r in enumerate(sorted(dev,key=lambda a:a['dataset']),1):
            name=r['dataset'];data=None
            for k in METHODS:
                file=ck/(name+'__'+k+'.json')
                if file.exists():
                    saved=load(file);need(saved['config_sha256']==sha(cp),'Checkpoint mismatch');rr=saved['rows']
                else:
                    if data is None:
                        need(len(entries[name])==1,'Missing TRAIN');data=list(read_train(z,entries[name][0],int(r['series_length'])));need(len(data)==int(r['n_train']) and all(y==folds[name][i][0] for i,(_,y) in enumerate(data)),'TRAIN labels/count mismatch');read+=len(data)
                    rr=method_run(k,name,[x for x,y in data],[y for x,y in data],folds[name],old)
                    atomic_json(file,dict(config_sha256=sha(cp),rows=rr))
                need(len(rr)==13 and {(a['mechanism'],a['requested_pct']) for a in rr}==set(CONDITIONS) and all(a['dataset']==name and a['method']==k for a in rr),'Incomplete checkpoint')
                for a in rr:
                    need(a['mask_sha256']==old[name,a['mechanism'],a['requested_pct'],'official_linear']['mask_sha256'],'Checkpoint mask mismatch')
                    if k in METHODS[:2]:compare(a,old[name,a['mechanism'],a['requested_pct'],k])
                allrows.extend(rr);print(f'[{j}/24] {name} | {k}: done',flush=True)
    glob,rank=summarize(allrows,24);write_csv(out/'comparators_by_dataset.csv',allrows);write_csv(out/'comparators_global.csv',glob)
    s=dict(script_version=VERSION,config_sha256=sha(cp),comparators_verified=True,issues=[],development_datasets=24,development_train_read_this_run=read,fold=0,confirmatory_series_read=0,test_series_read=0,rows=len(allrows),stage10_replay_rows=sum(r['method'] in METHODS[:2] for r in allrows),stage10_max_metric_delta=max(float(r['stage10_metric_delta']) for r in allrows if r['method'] in METHODS[:2]),ranking=rank,clean_global=[r for r in glob if r['requested_pct']==0],global_at_50pct=[r for r in glob if r['requested_pct']==50],output_sha256={fn:sha(out/fn) for fn in ('comparators_config.json','comparators_by_dataset.csv','comparators_global.csv')})
    atomic_json(marker,s);print(json.dumps(s,indent=2));print('Outputs:',out.resolve())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--self-test',action='store_true');p.add_argument('--local-test',action='store_true');a=p.parse_args();numba.set_num_threads(JOBS)
    with threadpool_limits(limits=JOBS):
        if a.local_test:local_test();return
        if a.self_test:self_test();return
        run(a.root)
if __name__=='__main__':main()
