"""Stage 14: specialist distance baseline, development-only.
DTW-AROW recurrence (Yurtman et al., ECML-PKDD 2023), univariate,
equal length, clean training, closed endpoints, squared Euclidean local cost,
full warping restrictions and observed-proportion adjustment. Independent
reimplementation; not the authors' package. No new dependencies.
https://github.com/aras-y/DTW_with_missing_values
Compare 1NN-DTW with linear interpolation and 1NN-DTW-AROW. Full fold 0
train/validation on datasets selected by an a priori DP cell budget only.
Reuse all stage 13 predictions' aggregate metrics on that exact subset.
"""
import argparse, hashlib, json, platform, statistics, time
from pathlib import Path, PurePosixPath
from collections import defaultdict
from zipfile import ZipFile
import numpy as np
import numba
from numba import njit, prange
from threadpoolctl import threadpool_limits
from codigo3 import read_train
from codigo5 import need, sha, load, read_csv, write_csv
from codigo6 import score, atomic_json
from codigo12 import lineage, interpolate, JOBS
from codigo13_corregido import masks, CONDITIONS, METHODS as PREVIOUS

VERSION='1.0'
CELL_CAP=50_000_000
METHODS=('dtw_linear','dtw_arow')
METRICS=('accuracy','balanced_accuracy','macro_f1','macro_f1_drop')
SOURCE='https://github.com/aras-y/DTW_with_missing_values/blob/master/dtw_missing/dtw_missing.py'

@njit(cache=True)
def distance(x,y,m,restricted):
    # x: observed query (unobserved entries arbitrary, never used), y: clean train.
    # Full restriction: vertical moves require current and previous query observed;
    # horizontal moves require current query observed. Diagonal always allowed.
    n=x.size; a=np.full(n+1,np.inf); b=np.full(n+1,np.inf); a[0]=0.
    for i in range(n):
        b[0]=np.inf
        obs=not restricted or m[i]
        vert=obs and (not restricted or m[max(0,i-1)])
        for j in range(n):
            cost=(x[i]-y[j])**2 if obs else 0.
            v=a[j]
            if vert: v=min(v,a[j+1])
            if obs: v=min(v,b[j])
            b[j+1]=cost+v
        a,b=b,a
    factor=2.*n/(n+np.sum(m)) if restricted else 1.
    return np.sqrt(a[n]*factor)

@njit(parallel=True,cache=True)
def neighbors(q,train,m,restricted):
    idx=np.empty(len(q),np.int64); bests=np.empty(len(q),np.float64)
    for i in prange(len(q)):
        best=np.inf; winner=-1
        for j in range(len(train)):
            d=distance(q[i],train[j],m[i],restricted)
            if d<best: best=d; winner=j
        idx[i]=winner; bests[i]=best
    return idx,bests

def reference(x,y,m,restricted):
    n=len(x); a=np.full((n+1,n+1),np.inf);a[0,0]=0
    for i in range(n):
        for j in range(n):
            ok=not restricted or m[i]
            prev=not restricted or m[max(0,i-1)]
            a[i+1,j+1]=(float(x[i]-y[j])**2 if ok else 0)+min(a[i,j],a[i,j+1] if ok and prev else np.inf,a[i+1,j] if ok else np.inf)
    return np.sqrt(a[-1,-1]*(2*n/(n+sum(m)) if restricted else 1))

def self_test():
    rng=np.random.default_rng(2026);n=5;x=rng.normal(size=n);y=rng.normal(size=n);full=np.ones(n,bool)
    need(distance(x,y,full,True)==distance(x,y,full,False),'Clean parity')
    for bit in range(1,2**n):
        m=np.array([(bit>>i)&1 for i in range(n)],bool);v=np.where(m,x,np.nan)
        a=distance(v,y,m,True);b=reference(v,y,m,True)
        need(np.isfinite(a) and np.isclose(a,b),'Reference recurrence mismatch')
        need(a==distance(np.where(m,x,1e9),y,m,True),'Missing value leakage')
    q=np.array([x,y]);ix,d=neighbors(q,q,np.ones(q.shape,bool),True)
    need(np.array_equal(ix,[0,1]) and np.array_equal(d,[0.,0.]),'1NN test failed')
    print('Stage 14 tests passed: clean parity, 31 masks, scalar recurrence, hidden-value invariance, 1NN.',flush=True)

def history(rows):
    out={}
    for r in rows:
        key=(r['dataset'],r['mechanism'],int(r['requested_pct']),r['method'])
        need(key not in out,'Duplicate historical row');out[key]=r
    return out

def compare_dataset(name,data,foldmap,old):
    x=np.asarray([r[0] for r in data],np.float64);y=np.asarray([r[1] for r in data]);v=np.array([foldmap[i][1]==0 for i in range(len(y))]);idx=np.flatnonzero(v)
    need(v.any() and (~v).any() and set(y[v])==set(y[~v]),'Invalid fold')
    tr=np.ascontiguousarray(x[~v].astype(np.float32).astype(np.float64));yt=y[~v];yv=y[v];xv=x[v];rows=[];base={}
    for mech,pct in CONDITIONS:
        m,h=masks([r[0] for r in data],idx,name,mech,pct)
        need(h==old[name,mech,pct,'official_linear']['mask_sha256'],'Mask mismatch against stage 13')
        raw=np.where(m,xv,np.nan);lin,_=interpolate(raw,m,False);lin=np.ascontiguousarray(lin,dtype=np.float64)
        # Match stage 13 float32 representation at observed positions.
        observed=np.ascontiguousarray(raw.astype(np.float32).astype(np.float64));m=np.ascontiguousarray(m)
        clean_pred=None
        for k in METHODS:
            t=time.perf_counter();ii,dd=neighbors(observed if k=='dtw_arow' else lin,tr,m,k=='dtw_arow');sec=time.perf_counter()-t
            need((ii>=0).all() and np.isfinite(dd).all(),'Invalid nearest neighbor');pred=yt[ii];s=score(yv,pred)
            if pct==0:
                base[k]=s['macro_f1']
                if clean_pred is None:clean_pred=pred
                else:need(np.array_equal(pred,clean_pred),'Clean DTW parity failed')
            rows.append(dict(dataset=name,method=k,mechanism=mech,requested_pct=pct,n_fit=len(yt),n_validation=len(yv),series_length=x.shape[1],mask_sha256=h,**s,macro_f1_drop=base[k]-s['macro_f1'],predict_seconds=sec))
    return rows

def aggregate(rows,selected):
    groups=defaultdict(list)
    for r in rows:groups[r['method'],r['mechanism'],int(r['requested_pct'])].append(r)
    out=[]; allmethods=(*PREVIOUS,*METHODS)
    need(set(groups)=={(k,m,p) for k in allmethods for m,p in CONDITIONS},'Missing groups')
    for (k,m,p),rr in sorted(groups.items()):
        need(len(rr)==len(selected) and {r['dataset'] for r in rr}==selected,'Unmatched subset')
        out.append(dict(method=k,mechanism=m,requested_pct=p,n_datasets=len(selected),**{a:statistics.fmean(float(r[a]) for r in rr) for a in METRICS}))
    rank=[]
    for k in allmethods:
        a=[r for r in out if r['method']==k and r['requested_pct']>0];rank.append(dict(method=k,mean_macro_f1=statistics.fmean(r['macro_f1'] for r in a),mean_balanced_accuracy=statistics.fmean(r['balanced_accuracy'] for r in a)))
    return out,sorted(rank,key=lambda r:-r['mean_macro_f1'])

def run(root):
    zp,dev,folds,ps,f,fh=lineage(root);p13=root/'resultados/13_comparadores';s13=load(p13/'comparators_summary.json')
    need(s13['comparators_verified'] and not s13['issues'] and s13['confirmatory_series_read']==s13['test_series_read']==0,'Stage 13 not verified')
    for fn,h in s13['output_sha256'].items():need(sha(p13/fn)==h,'Changed stage 13 file '+fn)
    c13=load(p13/'comparators_config.json');need(c13['freeze_sha256']==fh and c13['script_sha256']==sha(root/'codigo13_corregido.py'),'Stage 13 lineage mismatch')
    previous=read_csv(p13/'comparators_by_dataset.csv');old=history(previous);need(len(old)==24*13*6,'Stage 13 row count')
    selection=[]
    for r in sorted(dev,key=lambda r:r['dataset']):
        name=r['dataset'];n=int(r['series_length']);nv=sum(a[1]==0 for a in folds[name].values());nf=int(r['n_train'])-nv;cells=nf*nv*n*n
        selection.append(dict(dataset=name,n_fit=nf,n_validation=nv,series_length=n,dp_cells_per_condition=cells,selected=cells<=CELL_CAP))
    selected={r['dataset'] for r in selection if r['selected']};need(selected,'No eligible workload subset')
    out=root/'resultados/14_dtw_especializado';out.mkdir(parents=True,exist_ok=True);ck=out/'checkpoints';ck.mkdir(exist_ok=True)
    cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),candidate_freeze_sha256=fh,stage13_summary_sha256=sha(p13/'comparators_summary.json'),source=SOURCE,python=platform.python_version(),numba=numba.__version__,numpy=np.__version__,threads=JOBS,cell_cap=CELL_CAP,selection=selection,fold=0,replicate=0,conditions=[list(c) for c in CONDITIONS],method='1NN, unrestricted full grid, first original TRAIN index breaks ties, squared Euclidean cost, clean training; DTW-AROW full missing restrictions and proportion adjustment; independent implementation',scope='development workload subset only, no claim of full benchmark or official-package parity')
    cp=out/'dtw_config.json';marker=out/'dtw_summary.json'
    if cp.exists():need(load(cp)==cfg,'Stage 14 config changed')
    else:atomic_json(cp,cfg)
    if marker.exists():
        s=load(marker);need(s['config_sha256']==sha(cp),'Existing summary mismatch')
        for fn,h in s['output_sha256'].items():need(sha(out/fn)==h,'Changed output '+fn)
        print(json.dumps(s,indent=2));return
    write_csv(out/'workload_selection.csv',selection);rows=[];read=0
    print('Selected by workload:',len(selected),sorted(selected),flush=True)
    with ZipFile(zp) as z:
        entries=defaultdict(list)
        for e in z.infolist():
            n=PurePosixPath(e.filename).name
            if n.lower().endswith('_train.ts') and '__MACOSX' not in PurePosixPath(e.filename).parts:entries[n[:-9]].append(e)
        for j,r in enumerate([a for a in selection if a['selected']],1):
            name=r['dataset'];p=ck/(name+'.json')
            if p.exists():
                saved=load(p);need(saved['config_sha256']==sha(cp),'Checkpoint config mismatch');rr=saved['rows']
            else:
                need(len(entries[name])==1,'Missing TRAIN');data=list(read_train(z,entries[name][0],r['series_length']));need(len(data)==r['n_fit']+r['n_validation'] and all(y==folds[name][i][0] for i,(_,y) in enumerate(data)),'TRAIN mismatch');read+=len(data);rr=compare_dataset(name,data,folds[name],old);atomic_json(p,dict(config_sha256=sha(cp),rows=rr))
            need(len(rr)==26 and {(a['method'],a['mechanism'],a['requested_pct']) for a in rr}=={(k,m,p) for k in METHODS for m,p in CONDITIONS} and all(a['dataset']==name and a['mask_sha256']==old[name,a['mechanism'],a['requested_pct'],'official_linear']['mask_sha256'] for a in rr),'Incomplete checkpoint or mask mismatch')
            rows.extend(rr);print(f'[{j}/{len(selected)}] {name}: done',flush=True)
    glob,rank=aggregate(rows+[r for r in previous if r['dataset'] in selected],selected)
    write_csv(out/'dtw_by_dataset.csv',rows);write_csv(out/'matched_global.csv',glob)
    s=dict(script_version=VERSION,config_sha256=sha(cp),dtw_verified=True,issues=[],candidate_freeze_sha256=fh,selected_datasets=sorted(selected),n_selected=len(selected),n_excluded=24-len(selected),development_train_read_this_run=read,confirmatory_series_read=0,test_series_read=0,rows=len(rows),ranking=rank,global_at_50pct=[r for r in glob if r['requested_pct']==50],output_sha256={n:sha(out/n) for n in ('dtw_config.json','workload_selection.csv','dtw_by_dataset.csv','matched_global.csv')})
    atomic_json(marker,s);print(json.dumps(s,indent=2));print('Outputs:',out.resolve())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--self-test',action='store_true');a=p.parse_args();numba.set_num_threads(JOBS)
    with threadpool_limits(limits=JOBS):
        self_test()
        if not a.self_test:run(a.root)
if __name__=='__main__':main()
