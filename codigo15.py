"""Stage 15: paired latency and whole-process peak resident memory on the
stage-14 workload subset. One fresh subprocess per dataset/method. No TEST,
no confirmatory data, no model changes. Peak includes imports, data, fit,
JIT/cache loading and inference; NOT isolated model/inference memory.
"""
import argparse, ctypes, hashlib, json, os, platform, statistics, subprocess, sys, time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
import numba
from threadpoolctl import threadpool_limits
from codigo3 import read_train
from codigo5 import need, sha, load, read_csv, write_csv, MECHANISMS
from codigo6 import atomic_json, score
from codigo10 import factory, official_transform
from codigo12 import lineage, interpolate, transform_gap, JOBS
from codigo13_corregido import masks, linear_model
from codigo14 import neighbors, history

VERSION='1.0'; REPEATS=3
METHODS=('official_linear','gap_weighted','dtw_linear','dtw_arow')
CONDITIONS=[('clean',0)]+[(m,50) for m in MECHANISMS]
METRICS=('accuracy','balanced_accuracy','macro_f1')

def peak_bytes():
    if os.name=='nt':
        from ctypes import wintypes as wt
        class PMC(ctypes.Structure):
            _fields_=[('cb',wt.DWORD),('PageFaultCount',wt.DWORD)]+[(k,ctypes.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        k=ctypes.WinDLL('kernel32',use_last_error=True); p=ctypes.WinDLL('psapi',use_last_error=True)
        k.GetCurrentProcess.argtypes=[]; k.GetCurrentProcess.restype=wt.HANDLE
        p.GetProcessMemoryInfo.argtypes=[wt.HANDLE,ctypes.POINTER(PMC),wt.DWORD];p.GetProcessMemoryInfo.restype=wt.BOOL
        c=PMC();c.cb=ctypes.sizeof(c)
        if not p.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(c),c.cb):raise ctypes.WinError(ctypes.get_last_error())
        return int(c.PeakWorkingSetSize)
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)

def run_method(data,folds,name,method,expected):
    signals=[r[0] for r in data];x=np.asarray(signals,dtype=np.float64);y=np.asarray([r[1] for r in data]);v=np.array([folds[i]==0 for i in range(len(y))]);idx=np.flatnonzero(v)
    need(v.any() and (~v).any() and set(y[v])==set(y[~v]),'Invalid fold')
    xt=np.ascontiguousarray(x[~v].astype(np.float32));yt=y[~v];xv=x[v];yv=y[v]
    before=peak_bytes();t=time.perf_counter()
    if method in METHODS[:2]:
        tr=factory(JOBS);tr.fit(xt[:,None,:]);sc,clf=linear_model(official_transform(tr,xt),yt)
        def predict(raw,m):
            lin,u=interpolate(raw,m,method=='gap_weighted')
            f=transform_gap(tr,lin,u) if method=='gap_weighted' else official_transform(tr,lin)
            return clf.predict(sc.transform(f))
    else:
        train=np.ascontiguousarray(xt,dtype=np.float64)
        def predict(raw,m):
            if method=='dtw_arow':q=np.ascontiguousarray(raw.astype(np.float32).astype(np.float64))
            else:q=np.ascontiguousarray(interpolate(raw,m,False)[0],dtype=np.float64)
            ii,dd=neighbors(q,train,np.ascontiguousarray(m),method=='dtw_arow')
            need((ii>=0).all() and np.isfinite(dd).all(),'Invalid neighbors')
            return yt[ii]
    fit_ms=(time.perf_counter()-t)*1000;after_fit=peak_bytes();rows=[];max_delta=0.
    for mech,pct in CONDITIONS:
        m,h=masks(signals,idx,name,mech,pct);raw=np.where(m,xv,np.nan);e=expected[f'{mech}:{pct}'] if expected is not None else None
        if e is not None:need(h==e['mask_sha256'],'Historical mask mismatch')
        # Warm-up on identical input, exclude JIT and cache loading from timed repetitions.
        p0=predict(raw,m);s=score(yv,p0)
        if e is not None:
            delta=max(abs(s[k]-float(e[k])) for k in METRICS);max_delta=max(max_delta,delta);need(delta<=1e-10,f'Historical metric mismatch {name} {method} {mech}: {delta}')
        for rep in range(REPEATS):
            t=time.perf_counter_ns();pred=predict(raw,m);ms=(time.perf_counter_ns()-t)/1e6
            need(np.array_equal(pred,p0),'Nonrepeatable predictions')
            rows.append(dict(dataset=name,method=method,mechanism=mech,requested_pct=pct,repeat=rep,n_fit=len(yt),n_validation=len(yv),series_length=x.shape[1],mask_sha256=h,batch_ms=ms,ms_per_query=ms/len(yv),**s))
    end=peak_bytes();need(0<before<=after_fit<=end,'Nonmonotonic process peak')
    mem=dict(dataset=name,method=method,n_fit=len(yt),n_validation=len(yv),series_length=x.shape[1],peak_before_fit_bytes=before,peak_after_fit_bytes=after_fit,peak_pipeline_bytes=end,peak_pipeline_mib=end/2**20,fit_or_reference_setup_ms=fit_ms,max_historical_metric_delta=max_delta)
    return rows,mem

def worker(taskpath,resultpath):
    a=load(taskpath);name=a['dataset'];method=a['method'];need(method in METHODS,'Invalid method')
    with ZipFile(a['archive']) as z:
        ents=[e for e in z.infolist() if PurePosixPath(e.filename).name==name+'_TRAIN.ts' and '__MACOSX' not in PurePosixPath(e.filename).parts]
        need(len(ents)==1,'Missing TRAIN member');data=list(read_train(z,ents[0],a['series_length']))
    need(len(data)==len(a['folds'])==len(a['labels']) and [y for _,y in data]==a['labels'],'TRAIN/fold mismatch')
    numba.set_num_threads(JOBS)
    with threadpool_limits(limits=JOBS):rows,mem=run_method(data,a['folds'],name,method,a['expected'])
    atomic_json(resultpath,dict(task_sha256=sha(taskpath),rows=rows,memory=mem))

def aggregate(rows,mem,n):
    groups=defaultdict(list)
    for r in rows:groups[r['dataset'],r['method'],r['mechanism'],r['requested_pct']].append(r)
    need(len(groups)==n*len(METHODS)*len(CONDITIONS),'Missing timing groups')
    med=[]
    for (d,k,m,p),rr in sorted(groups.items()):
        need(len(rr)==REPEATS and {r['repeat'] for r in rr}==set(range(REPEATS)),'Missing repeats')
        med.append(dict(dataset=d,method=k,mechanism=m,requested_pct=p,n_validation=rr[0]['n_validation'],median_batch_ms=statistics.median(r['batch_ms'] for r in rr),median_ms_per_query=statistics.median(r['ms_per_query'] for r in rr)))
    overall=[]; by={(r['dataset'],r['mechanism'],r['requested_pct'],r['method']):r for r in med}; mm={(r['dataset'],r['method']):r for r in mem};need(len(mm)==n*len(METHODS),'Missing memory groups')
    for k in METHODS:
        rr=[r for r in med if r['method']==k and r['requested_pct']>0];mr=[r for r in mem if r['method']==k];need(len(rr)==n*4 and len(mr)==n,'Unmatched subset')
        overall.append(dict(method=k,n_datasets=n,n_missing_conditions=len(rr),median_batch_ms=statistics.median(r['median_batch_ms'] for r in rr),median_ms_per_query=statistics.median(r['median_ms_per_query'] for r in rr),median_paired_latency_ratio_vs_maskrocket=statistics.median(r['median_batch_ms']/by[r['dataset'],r['mechanism'],r['requested_pct'],'gap_weighted']['median_batch_ms'] for r in rr),median_peak_pipeline_mib=statistics.median(r['peak_pipeline_mib'] for r in mr),max_peak_pipeline_mib=max(r['peak_pipeline_mib'] for r in mr),median_paired_peak_ratio_vs_maskrocket=statistics.median(r['peak_pipeline_bytes']/mm[r['dataset'],'gap_weighted']['peak_pipeline_bytes'] for r in mr)))
    return med,overall

def run(root):
    root=root.resolve();zp,dev,folds,ps,f,fh=lineage(root);p14=root/'resultados/14_dtw_especializado';p13=root/'resultados/13_comparadores';s14=load(p14/'dtw_summary.json');s13=load(p13/'comparators_summary.json')
    for folder,s,k in [(p14,s14,'dtw_verified'),(p13,s13,'comparators_verified')]:
        need(s[k] and not s['issues'] and s['test_series_read']==s['confirmatory_series_read']==0,'Unverified previous stage')
        for fn,h in s['output_sha256'].items():need(sha(folder/fn)==h,'Changed file '+fn)
    c14=load(p14/'dtw_config.json');need(c14['candidate_freeze_sha256']==fh==s14['candidate_freeze_sha256'] and c14['script_sha256']==sha(root/'codigo14.py') and c14['stage13_summary_sha256']==sha(p13/'comparators_summary.json'),'Stage 14 lineage mismatch')
    names=sorted(s14['selected_datasets']);lookup={r['dataset']:r for r in dev};need(len(names)==s14['n_selected']==8 and set(names)<=set(lookup),'Unexpected subset')
    old=history(read_csv(p13/'comparators_by_dataset.csv')+read_csv(p14/'dtw_by_dataset.csv'))
    out=root/'resultados/15_memoria_dtw';out.mkdir(parents=True,exist_ok=True);ck=out/'checkpoints';ck.mkdir(exist_ok=True)
    cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),archive_sha256=ps['archive_sha256'],freeze_sha256=fh,stage14_summary_sha256=sha(p14/'dtw_summary.json'),stage13_summary_sha256=sha(p13/'comparators_summary.json'),source_hashes={k:sha(root/k) for k in ('codigo12.py','codigo13_corregido.py','codigo14.py')},datasets=names,methods=list(METHODS),conditions=[list(c) for c in CONDITIONS],repeats=REPEATS,threads=JOBS,python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),memory_definition='absolute lifetime peak resident memory per fresh worker, includes imports, data, fit, JIT/cache and inference; not isolated model or inference-only memory',timing_definition='full validation batch, observed-only preprocessing plus prediction, warmed up, mask generation excluded')
    cp=out/'memory_config.json';mark=out/'memory_summary.json'
    if cp.exists():need(load(cp)==cfg,'Configuration changed; preserve old results')
    else:atomic_json(cp,cfg)
    if mark.exists():
        s=load(mark);need(s['config_sha256']==sha(cp),'Summary mismatch')
        for fn,h in s['output_sha256'].items():need(sha(out/fn)==h,'Changed output '+fn)
        print(json.dumps(s,indent=2));return
    rows=[];mem=[]
    for d in names:
        n=int(lookup[d]['n_train']);fm=folds[d];need(set(fm)==set(range(n)),'Invalid fold indices')
        for k in METHODS:
            task=ck/f'{d}_{k}_task.json';res=ck/f'{d}_{k}_result.json'
            a=dict(config_sha256=sha(cp),dataset=d,method=k,archive=str(zp.resolve()),series_length=int(lookup[d]['series_length']),folds=[fm[i][1] for i in range(n)],labels=[fm[i][0] for i in range(n)],expected={f'{m}:{p}':old[d,m,p,k] for m,p in CONDITIONS})
            if task.exists():need(load(task)==a,'Task mismatch')
            else:atomic_json(task,a)
            if not res.exists():subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(task),str(res)],cwd=root,check=True)
            b=load(res);need(b['task_sha256']==sha(task),'Checkpoint mismatch');rr=b['rows'];mr=b['memory'];need(len(rr)==len(CONDITIONS)*REPEATS and {(r['mechanism'],r['requested_pct'],r['repeat']) for r in rr}=={(m,p,i) for m,p in CONDITIONS for i in range(REPEATS)} and all(r['dataset']==d and r['method']==k and r['mask_sha256']==a['expected'][f"{r['mechanism']}:{r['requested_pct']}"]['mask_sha256'] for r in rr) and mr['dataset']==d and mr['method']==k and mr['max_historical_metric_delta']<=1e-10,'Invalid checkpoint')
            rows+=rr;mem.append(mr);print(f'{d} / {k}: verified',flush=True)
    med,glob=aggregate(rows,mem,len(names));write_csv(out/'timing_repeats.csv',rows);write_csv(out/'timing_by_dataset.csv',med);write_csv(out/'process_memory.csv',mem);write_csv(out/'efficiency_global.csv',glob)
    s=dict(script_version=VERSION,config_sha256=sha(cp),candidate_freeze_sha256=fh,memory_verified=True,issues=[],n_datasets=len(names),isolated_workers=len(mem),timing_rows=len(rows),confirmatory_series_read=0,test_series_read=0,peak_memory_scope=cfg['memory_definition'],max_historical_metric_delta=max(r['max_historical_metric_delta'] for r in mem),efficiency=glob,output_sha256={fn:sha(out/fn) for fn in ('memory_config.json','timing_repeats.csv','timing_by_dataset.csv','process_memory.csv','efficiency_global.csv')})
    atomic_json(mark,s);print(json.dumps(s,indent=2));print('Outputs:',out)

def self_test():
    p=peak_bytes();need(p>0,'Peak RSS unavailable');r=np.random.default_rng(2026);x=r.normal(size=(12,37));data=[(z.tolist(),str(i%2)) for i,z in enumerate(x)];folds=[0 if i<4 else 1 for i in range(12)];rows=[];mem=[]
    for k in METHODS:
        rr,m=run_method(data,folds,'synthetic',k,None);rows+=rr;mem.append(m)
    _,g=aggregate(rows,mem,1);need(len(g)==4 and len(rows)==60,'Self-test counts');print('Stage 15 tests passed: peak memory API, four classifiers, repeated predictions, aggregation.',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--self-test',action='store_true');p.add_argument('--worker',nargs=2,type=Path);a=p.parse_args()
    if a.worker:worker(*a.worker);return
    if a.self_test:
        numba.set_num_threads(JOBS)
        with threadpool_limits(limits=JOBS):self_test()
    else:run(a.root)
if __name__=='__main__':main()
