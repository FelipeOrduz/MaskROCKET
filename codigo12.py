"""Stage 12: isolated Gap-Aware PPV and paired CPU latency benchmark.
Frozen stage 11 candidate; development TRAIN fold 0 only. No tuning or TEST access.
Keep stages 03,05,06,08,09,10,11 unchanged. Python 3.12 / aeon 1.4.0.
"""
import argparse, hashlib, json, platform, statistics, time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
import numba, sklearn
from numba import njit, prange
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from threadpoolctl import threadpool_limits, threadpool_info
from codigo3 import read_train
from codigo5 import need, sha, load, read_csv, write_csv, observed_masks, missing_count, MECHANISMS
from codigo6 import verify, atomic_json
from codigo8 import POS
from codigo9 import prepare
from codigo10 import weighted_features, factory, official_transform, parity

VERSION='1.0'; SEED=2026; FEATURES=1008; JOBS=2
METHODS=('official_linear','gap_weighted'); CONDITIONS=[('clean',0)]+[(m,50) for m in MECHANISMS]
REPEATS=5; MAX_BATCH=32

@njit(parallel=True, fastmath=True, cache=True)
def gap_features(lin,u,ds,counts,biases,pos):
    """Same float32 convolution order, padding and gap weights as stage 10.
    Only the frozen gap variant is computed; no alternative feature buffers.
    Gap weights are strictly positive for finite u, so no fallback is necessary.
    """
    ns,n=lin.shape;out=np.empty((ns,biases.size),np.float32)
    for i in prange(ns):
        offset=0
        for a in range(len(ds)):
            d=ds[a];pad=4*d;nb=counts[a]
            alpha=-lin[i].copy();gamma=np.zeros((9,n),np.float32);gamma[4]=np.float32(3)*lin[i]
            gu=np.zeros((9,n),np.float64)
            for j in range(9):
                shift=(j-4)*d
                for t in range(n):
                    ix=t+shift
                    if 0<=ix<n:
                        gu[j,t]=u[i,ix]
                        if j!=4:gamma[j,t]=np.float32(3)*lin[i,ix]
                if j!=4:
                    if shift<0:alpha[-shift:]=alpha[-shift:]-lin[i,:n+shift]
                    else:alpha[:n-shift]=alpha[:n-shift]-lin[i,shift:]
            us=gu.sum(axis=0)
            for k in range(84):
                p0,p1,p2=pos[k];c=alpha+gamma[p0]+gamma[p1]+gamma[p2]
                start=0;end=n
                if (a+k)%2==1:start=pad;end=n-pad
                den=0.;acc=np.zeros(nb,np.float64)
                for t in range(start,end):
                    g=1./(1.+(us[t]+3.*(gu[p0,t]+gu[p1,t]+gu[p2,t]))/(18.*d*d))
                    den+=g
                    for b in range(nb):
                        if c[t]>biases[offset+b]:acc[b]+=g
                for b in range(nb):out[i,offset+b]=acc[b]/den
                offset+=nb
    return out

def interpolate(v,m,gap=False):
    need(v.ndim==2 and v.shape==m.shape and m.any(axis=1).all(),'Invalid mask')
    need(np.isfinite(v[m]).all() and np.isnan(v[~m]).all(),'Observed-only input required')
    n=v.shape[1];t=np.arange(n);lin=np.empty(v.shape,np.float32)
    u=np.empty(v.shape,np.float64) if gap else None
    for i in range(len(v)):
        ix=np.flatnonzero(m[i]);lin[i]=np.interp(t,ix,v[i,ix])
        if gap:
            j=np.searchsorted(ix,t);left=ix[np.maximum(j-1,0)];right=ix[np.minimum(j,len(ix)-1)]
            u[i]=np.where(t<ix[0],(ix[0]-t)**2,np.where(t>ix[-1],(t-ix[-1])**2,(t-left)*(right-t)))
            u[i,m[i]]=0.
    return lin,u

def transform_gap(tr,lin,u):
    _,_,ds,counts,bias=tr.parameters
    need(len(bias)==FEATURES and 84*sum(counts)==FEATURES,'Official feature layout changed')
    return gap_features(lin,u,ds,counts,bias,POS)

def exact(new,old):
    need(new.shape==old.shape and np.isfinite(new).all(),'Invalid new features')
    delta=float(np.max(np.abs(new-old)))
    # Require bitwise identity, not merely similar predictions. Stop if compiler changes rounding.
    need(np.array_equal(new,old),f'Frozen gap features not exactly reproduced: max error {delta:.9g}')
    return delta

def kernel_test():
    rng=np.random.default_rng(SEED)
    for n in (15,37,128):
        x=rng.normal(size=(4,n));ds=np.array(sorted({1,(n-1)//8}),np.int32);counts=np.full(len(ds),2,np.int32);bias=rng.normal(size=84*sum(counts)).astype(np.float32);fb=np.full(len(bias),.42,np.float32)
        for p in (0.,.2,.5,.8):
            m=rng.random(x.shape)>=p;m[:,0]=True
            if p==.8:m[0]=False;m[0,n//2]=True
            v=np.where(m,x,np.nan);_,l,u=prepare(v,m);l=l.astype(np.float32)
            ll,uu=interpolate(v,m,True);need(np.array_equal(l,ll) and np.array_equal(u,uu),'Preprocessing parity failed')
            old=weighted_features(l,m,u,ds,counts,bias,POS,fb)[3]
            new=gap_features(ll,uu,ds,counts,bias,POS);exact(new,old)
    print('Synthetic tests passed: exact frozen gap features, padding, clean and sparse signals.',flush=True)

def self_test():
    kernel_test();rng=np.random.default_rng(SEED);x=rng.normal(size=(12,37)).astype(np.float32);tr=factory(JOBS);tr.fit(x[:,None,:]);ft=official_transform(tr,x);fb=ft.mean(axis=0)
    sc=StandardScaler(with_mean=False).fit(ft);clf=RidgeClassifier(alpha=1.,solver='lsqr').fit(sc.transform(ft),np.repeat(['a','b'],6))
    for m in (np.ones_like(x,dtype=bool),rng.random(x.shape)>.5):
        m[:,0]=True;v=np.where(m,x,np.nan).astype(np.float64);l,u=interpolate(v,m,True);_,_,ds,counts,bias=tr.parameters
        ref=weighted_features(l,m,u,ds,counts,bias,POS,fb);f=transform_gap(tr,l,u);exact(f,ref[3]);parity(ref[0],official_transform(tr,l))
        need(np.array_equal(clf.predict(sc.transform(f)),clf.predict(sc.transform(ref[3]))),'Prediction parity failed')
    print('Official aeon self-test passed.',flush=True)

def lineage(root):
    import aeon
    zp,dev,folds,ps,ms=verify(root);base=root/'resultados';p=base/'11_reproducibilidad';p10=base/'10_official_pooling';s=load(p/'reproducibility_summary.json');f=load(p/'candidate_freeze.json');c10=load(p10/'official_config.json');s10=load(p10/'official_summary.json')
    need(s['reproducibility_verified'] and s['candidate_frozen'] and not s['issues'] and s['stage06_replay_mismatches']==s['stage10_replay_mismatches']==0,'Stage 11 not verified')
    need(s['confirmatory_series_read']==s['test_series_read']==0,'Invalid stage 11 access')
    for filename,h in s['output_sha256'].items():need(sha(p/filename)==h,'Changed stage 11 file '+filename)
    need(f['candidate']=='gap_weighted' and f['features']==FEATURES and f['threads']==JOBS and f['seed']==SEED and f['alpha']==1. and f['solver']=='lsqr','Frozen settings mismatch')
    need(f['stage10_config_sha256']==sha(p10/'official_config.json')==s10['config_sha256'] and f['stage10_script_sha256']==sha(root/'codigo10.py'),'Frozen source mismatch')
    need(f['protocol_sha256']==ms['protocol_summary_sha256'],'Frozen protocol mismatch')
    for filename,h in c10['imports_sha256'].items():need(sha(root/filename)==h,'Changed dependency '+filename)
    for k,v in [('aeon',aeon.__version__),('numpy',np.__version__),('numba',numba.__version__),('sklearn',sklearn.__version__)]:need(c10[k]==v,'Environment changed: '+k)
    return zp,dev,folds,ps,f,sha(p/'candidate_freeze.json')

def masks_for(x,ids,name,mech,pct):
    if pct==0:return np.ones(x.shape,dtype=bool)
    m=np.empty(x.shape,dtype=bool)
    for j,i in enumerate(ids):
        bits=dict(observed_masks(x[j].tolist(),name,'TRAIN',int(i),0,mech,(pct,)))[pct];need(bits.bit_count()==x.shape[1]-missing_count(x.shape[1],pct),'Mask count mismatch');m[j]=[(bits>>k)&1 for k in range(x.shape[1])]
    return m

def timed(tr,sc,clf,v,m,method):
    a=time.perf_counter_ns();l,u=interpolate(v,m,method=='gap_weighted');b=time.perf_counter_ns()
    f=transform_gap(tr,l,u) if method=='gap_weighted' else official_transform(tr,l);c=time.perf_counter_ns()
    pred=clf.predict(sc.transform(f));d=time.perf_counter_ns()
    return ((b-a)/1e6,(c-b)/1e6,(d-c)/1e6,(d-a)/1e6),pred

def dataset_run(name,data,foldmap):
    x=np.asarray([r[0] for r in data],np.float64);y=np.asarray([r[1] for r in data]);val=np.array([foldmap[i][1]==0 for i in range(len(y))]);ids=np.flatnonzero(val)
    need(val.any() and (~val).any() and set(y[val])==set(y[~val]),'Invalid fold')
    tr=factory(JOBS);tr.fit(x[~val,None,:].astype(np.float32));ft=official_transform(tr,x[~val].astype(np.float32));fb=ft.mean(axis=0);sc=StandardScaler(with_mean=False).fit(ft);clf=RidgeClassifier(alpha=1.,solver='lsqr').fit(sc.transform(ft),y[~val]);_,_,ds,counts,bias=tr.parameters
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256((name+'|2026|latency').encode()).digest()[:8],'big'));ids=np.sort(rng.choice(ids,min(MAX_BATCH,len(ids)),replace=False));xx=x[ids];rows=[]
    for mech,pct in CONDITIONS:
        mm=masks_for(xx,ids,name,mech,pct);vv=np.where(mm,xx,np.nan);l,u=interpolate(vv,mm,True);ref=weighted_features(l,mm,u,ds,counts,bias,POS,fb);new=transform_gap(tr,l,u);exact(new,ref[3]);parity(ref[0],official_transform(tr,l));need(np.array_equal(clf.predict(sc.transform(new)),clf.predict(sc.transform(ref[3]))),'Frozen prediction mismatch')
        if pct==0:exact(new,ref[0])
        for size in sorted({1,len(ids)}):
            v=np.ascontiguousarray(vv[:size]);m=np.ascontiguousarray(mm[:size]);results={k:[] for k in METHODS}
            # Both paths warmed up; mask generation, file I/O and compilation excluded.
            for k in METHODS:timed(tr,sc,clf,v,m,k)
            for rep in range(REPEATS):
                for k in (METHODS if rep%2==0 else METHODS[::-1]):
                    times,_=timed(tr,sc,clf,v,m,k);results[k].append(times)
            for k in METHODS:
                for rep,t in enumerate(results[k]):
                    rows.append(dict(dataset=name,mechanism=mech,requested_pct=pct,batch_size=size,series_length=x.shape[1],n_features=FEATURES,method=k,repeat=rep,preprocess_ms=t[0],transform_ms=t[1],classifier_ms=t[2],total_ms=t[3],ms_per_series=t[3]/size,feature_output_bytes=size*FEATURES*4,mask_sha256=hashlib.sha256(m.tobytes()).hexdigest(),sample_indices=';'.join(map(str,ids[:size]))))
    return rows,len(ids)

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['dataset'],r['mechanism'],r['requested_pct'],r['batch_size'],r['method']].append(r)
    by=[]
    for (d,m,p,b,k),rr in sorted(groups.items()):
        need(len(rr)==REPEATS,'Incomplete timing repetitions')
        by.append(dict(dataset=d,mechanism=m,requested_pct=p,batch_size=b,batch_mode='single' if b==1 else 'batch',series_length=rr[0]['series_length'],method=k,**{a:statistics.median(r[a] for r in rr) for a in ('preprocess_ms','transform_ms','classifier_ms','total_ms','ms_per_series')}))
    pairs=defaultdict(dict)
    for r in by:pairs[r['dataset'],r['mechanism'],r['requested_pct'],r['batch_size']][r['method']]=r
    ratios=[]
    for (d,m,p,b),rr in sorted(pairs.items()):
        need(set(rr)==set(METHODS),'Missing paired timing');a=rr[METHODS[0]]['total_ms'];g=rr[METHODS[1]]['total_ms'];ratios.append(dict(dataset=d,mechanism=m,requested_pct=p,batch_size=b,batch_mode='single' if b==1 else 'batch',official_ms=a,maskrocket_ms=g,latency_ratio=g/a,overhead_pct=100*(g/a-1)))
    overall=[]
    for mode in ('single','batch'):
        rr=[r for r in ratios if r['batch_mode']==mode and r['requested_pct']>0];need(rr,'Missing timing groups')
        overall.append(dict(batch_mode=mode,n_dataset_conditions=len(rr),median_paired_latency_ratio=statistics.median(r['latency_ratio'] for r in rr),median_official_batch_ms=statistics.median(r['official_ms'] for r in rr),median_maskrocket_batch_ms=statistics.median(r['maskrocket_ms'] for r in rr)))
    return by,ratios,overall

def run(root):
    zp,dev,folds,ps,f,freezehash=lineage(root);out=root/'resultados/12_eficiencia';out.mkdir(parents=True,exist_ok=True);ck=out/'checkpoints';ck.mkdir(exist_ok=True)
    cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),freeze_sha256=freezehash,archive_sha256=ps['archive_sha256'],dependencies={n:sha(root/n) for n in ('codigo3.py','codigo5.py','codigo6.py','codigo8.py','codigo9.py','codigo10.py')},jobs=JOBS,python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),threadpools=threadpool_info(),conditions=[list(c) for c in CONDITIONS],fold=0,replicate=0,repeats=REPEATS,max_batch=MAX_BATCH,scope='development latency diagnostic; one frozen model per dataset; identical samples; no TEST; memory footprint only feature output, not peak RSS')
    cp=out/'efficiency_config.json';marker=out/'efficiency_summary.json'
    if cp.exists():need(load(cp)==cfg,'Configuration changed; use original environment or separate output')
    else:atomic_json(cp,cfg)
    if marker.exists():
        s=load(marker);need(s['config_sha256']==sha(cp),'Existing summary mismatch')
        for fn,h in s['output_sha256'].items():need(sha(out/fn)==h,'Changed output '+fn)
        print(json.dumps(s,indent=2));return
    rows=[];read=0;samples=0
    with ZipFile(zp) as z:
        entries=defaultdict(list)
        for e in z.infolist():
            n=PurePosixPath(e.filename).name
            if n.lower().endswith('_train.ts') and '__MACOSX' not in PurePosixPath(e.filename).parts:entries[n[:-9]].append(e)
        for j,r in enumerate(sorted(dev,key=lambda r:r['dataset']),1):
            name=r['dataset'];p=ck/(name+'.json')
            if p.exists():
                saved=load(p);need(saved['config_sha256']==sha(cp),'Checkpoint mismatch');rr=saved['rows'];n=saved['sample_count']
            else:
                need(len(entries[name])==1,'Missing TRAIN');data=list(read_train(z,entries[name][0],int(r['series_length'])));need(len(data)==int(r['n_train']) and all(y==folds[name][i][0] for i,(_,y) in enumerate(data)),'TRAIN mismatch');read+=len(data);rr,n=dataset_run(name,data,folds[name]);atomic_json(p,dict(config_sha256=sha(cp),rows=rr,sample_count=n))
            expected={(m,p,b,k,rep) for m,p in CONDITIONS for b in {1,n} for k in METHODS for rep in range(REPEATS)}
            need(len(rr)==len(expected) and {(a['mechanism'],a['requested_pct'],a['batch_size'],a['method'],a['repeat']) for a in rr}==expected and all(a['dataset']==name for a in rr),'Incomplete checkpoint');rows.extend(rr);samples+=n;print(f'[{j}/24] {name}: timing and frozen-feature parity verified',flush=True)
    by,ratios,overall=summarize(rows);write_csv(out/'timing_repeats.csv',rows);write_csv(out/'timing_by_dataset.csv',by);write_csv(out/'paired_latency.csv',ratios);write_csv(out/'latency_global.csv',overall)
    s=dict(script_version=VERSION,config_sha256=sha(cp),candidate_freeze_sha256=freezehash,efficiency_verified=True,issues=[],development_datasets=24,development_train_read_this_run=read,sampled_validation_series=samples,confirmatory_series_read=0,test_series_read=0,timing_rows=len(rows),exact_gap_feature_parity=True,latency=overall,peak_memory_measured=False,feature_output_bytes_per_series=FEATURES*4,output_sha256={fn:sha(out/fn) for fn in ('efficiency_config.json','timing_repeats.csv','timing_by_dataset.csv','paired_latency.csv','latency_global.csv')})
    atomic_json(marker,s);print(json.dumps(s,indent=2));print('Outputs:',out.resolve())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--self-test',action='store_true');p.add_argument('--kernel-test',action='store_true');a=p.parse_args();numba.set_num_threads(JOBS)
    with threadpool_limits(limits=JOBS):
        if a.kernel_test:kernel_test();return
        self_test()
        if not a.self_test:run(a.root)
if __name__=='__main__':main()
