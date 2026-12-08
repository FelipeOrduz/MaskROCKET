"""Stage 16: frozen confirmatory UCR88 benchmark. Prepare manifest before opening TEST.
No tuning. Reuse stage 10/12 features, stage 13 comparator budgets, stage 14 DTW.
Full official TRAIN; full official TEST; five nested mask realizations. CPU only.
"""
import argparse, hashlib, json, platform, time, statistics
from pathlib import Path, PurePosixPath
from collections import defaultdict
from zipfile import ZipFile
import numpy as np
import numba
from threadpoolctl import threadpool_limits
from codigo3 import read_train
from codigo5 import need, sha, load, read_csv, write_csv, observed_masks, missing_count, MECHANISMS
from codigo6 import atomic_json, score
from codigo10 import factory, official_transform, weighted_features, parity
from codigo12 import lineage, interpolate, transform_gap, exact, JOBS, POS
from codigo13_corregido import make_external, linear_model, large_transform, METHODS as EXTERNAL_METHODS
from codigo14 import neighbors, CELL_CAP

VERSION='1.0'; SEED=2026; RATES=(20,50,80); REPS=tuple(range(5)); BATCH=128
CORE=('official_linear','gap_weighted','support_valid','support_weighted')
EXTERNAL=EXTERNAL_METHODS[2:]; DTW=('dtw_linear','dtw_arow'); METHODS=CORE+EXTERNAL
CONDS=[('clean',0,-1)]+[(m,p,r) for m in MECHANISMS for r in REPS for p in RATES]
METRICS=('accuracy','balanced_accuracy','macro_f1')

def masks(x,name,mech,pct,rep,start=0,cache=None):
    if pct==0:return np.ones(x.shape,bool),''
    n=x.shape[1];m=np.empty(x.shape,bool);h=hashlib.sha256()
    for j,row in enumerate(x):
        bits=cache[mech,pct,rep][start+j] if cache is not None else dict(observed_masks(row.tolist(),name,'TEST',start+j,rep,mech,(pct,)))[pct]
        need(bits.bit_count()==n-missing_count(n,pct),'Wrong missing count')
        m[j]=np.unpackbits(np.frombuffer(bits.to_bytes((n+7)//8,'little'),dtype=np.uint8),bitorder='little',count=n)
        h.update(json.dumps([name,'TEST',start+j,rep,mech,pct,hex(bits)],separators=(',',':')).encode()+b'\n')
    return m,h.hexdigest()

def mask_cache(x,name):
    # Reuse integer masks across methods, not a dense 60 x TEST array.
    out={}
    for mech in MECHANISMS:
        for rep in REPS:
            values={p:[] for p in RATES}
            for i,row in enumerate(x):
                for p,bits in observed_masks(row.tolist(),name,'TEST',i,rep,mech,RATES):values[p].append(bits)
            for p,v in values.items():out[mech,p,rep]=v
    return out

def selection(conf):
    return [dict(dataset=r['dataset'],family=r['family'],n_train=int(r['n_train']),n_test=int(r['n_test_metadata']),series_length=int(r['series_length']),dtw_cells=int(r['n_train'])*int(r['n_test_metadata'])*int(r['series_length'])**2,dtw_eligible=int(r['n_train'])*int(r['n_test_metadata'])*int(r['series_length'])**2<=CELL_CAP) for r in sorted(conf,key=lambda x:x['dataset'])]

def plan(root):
    import aeon, sklearn, scipy
    zp,dev,folds,ps,f,fh=lineage(root);base=root/'resultados';p=base/'04_protocolo'
    for stage,summary,flag in [('13_comparadores','comparators_summary.json','comparators_verified'),('14_dtw_especializado','dtw_summary.json','dtw_verified'),('15_memoria_dtw','memory_summary.json','memory_verified')]:
        folder=base/stage;s=load(folder/summary)
        need(s[flag] and not s['issues'] and s['confirmatory_series_read']==s['test_series_read']==0,'Unverified '+stage)
        for fn,h in s['output_sha256'].items():need(sha(folder/fn)==h,'Changed '+stage+'/'+fn)
        if stage=='15_memoria_dtw':need(s['candidate_freeze_sha256']==fh,'Freeze mismatch')
    for folder,fn,script in [('12_eficiencia','efficiency_config.json','codigo12.py'),('13_comparadores','comparators_config.json','codigo13_corregido.py'),('14_dtw_especializado','dtw_config.json','codigo14.py'),('15_memoria_dtw','memory_config.json','codigo15.py')]:
        need(load(base/folder/fn)['script_sha256']==sha(root/script),'Changed previous script '+script)
    conf=read_csv(p/'confirmatory_88.csv');sel=selection(conf)
    need(len(sel)==len({r['dataset'] for r in sel})==88 and not ({r['dataset'] for r in sel}&{r['dataset'] for r in dev}),'Confirmatory membership mismatch')
    need(sum(r['n_train'] for r in sel)==42973,'TRAIN count mismatch')
    need(all(r['n_test']>0 and r['series_length']>=15 for r in sel),'Invalid metadata')
    need(f['rates_pct']==list(RATES) and f['mechanisms']==list(MECHANISMS) and f['replicates']==list(REPS),'Frozen condition mismatch')
    cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),freeze_sha256=fh,protocol_sha256=sha(p/'protocol_summary.json'),archive_sha256=ps['archive_sha256'],sources={k:sha(root/k) for k in ('codigo3.py','codigo5.py','codigo6.py','codigo8.py','codigo9.py','codigo10.py','codigo12.py','codigo13_corregido.py','codigo14.py','codigo15.py')},stage15_summary_sha256=sha(base/'15_memoria_dtw/memory_summary.json'),seed=SEED,threads=JOBS,batch=BATCH,methods=list(METHODS),specialist_methods=list(DTW),specialist_cell_cap=CELL_CAP,conditions=[list(c) for c in CONDS],selection=sel,external_parameters={k:repr(make_external(k)) for k in EXTERNAL},environment=dict(python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,aeon=aeon.__version__),train='full official TRAIN, complete, no tuning',test='full official TEST; only synthetic mask generator sees hidden values; clean scored separately; no per-test adaptation',primary='paired dataset mean Macro-F1 gap_weighted minus official_linear, equal weights over 4 mechanisms, 3 rates, 5 replicates; 88 datasets',inference='two-sided dataset sign-flip Monte Carlo 100000 draws, seed 2026; percentile paired dataset bootstrap 10000 draws, 95% CI; family-block sign-flip and family-cluster bootstrap sensitivity; assumptions of sign exchangeability and independence across units; other comparisons descriptive',metrics='same stage06 score: macro F1 over labels present in TEST; predictions outside these labels counted as errors in accuracy and false negatives for true labels',specialist='independent stage14 DTW reimplementation; full TRAIN and TEST only if metadata cell budget per condition <= cap; matched subset comparisons, no claim of original package parity',failure='stop without dropping any dataset or method; resume same manifest only')
    out=base/'16_confirmatorio';out.mkdir(parents=True,exist_ok=True);cp=out/'confirmatory_config.json'
    if cp.exists():need(load(cp)==cfg,'Confirmatory manifest changed; refuse to mix results')
    else:atomic_json(cp,cfg)
    sp=out/'workload_selection.csv'
    if sp.exists():need(read_csv(sp)==[{k:str(v) for k,v in r.items()} for r in sel],'Changed selection')
    else:write_csv(sp,sel)
    return zp,sel,out,cp

def fit_group(group,xt,yt):
    if group=='core':
        tr=factory(JOBS);tr.fit(xt[:,None,:]);ft=official_transform(tr,xt);sc,clf=linear_model(ft,yt);fb=ft.mean(axis=0);_,_,ds,counts,bias=tr.parameters
        def predict(raw,m):
            l,u=interpolate(raw,m,True);a=official_transform(tr,l)
            f=weighted_features(l,m,u,ds,counts,bias,POS,fb);parity(f[0],a)
            g=transform_gap(tr,l,u);exact(g,f[3])
            if m.all():
                need(np.array_equal(g,a) and np.array_equal(f,np.broadcast_to(a,f.shape)),'Clean feature parity failed')
            return {k:clf.predict(sc.transform(v)) for k,v in zip(CORE,(a,g,f[1],f[2]))}
        return predict
    if group=='dtw':
        train=np.ascontiguousarray(xt,dtype=np.float64)
        def predict(raw,m):
            l=np.ascontiguousarray(interpolate(raw,m,False)[0],dtype=np.float64);q=np.ascontiguousarray(raw.astype(np.float32).astype(np.float64));out={}
            for k in DTW:
                ix,d=neighbors(q if k=='dtw_arow' else l,train,np.ascontiguousarray(m),k=='dtw_arow');need((ix>=0).all() and np.isfinite(d).all(),'Invalid DTW neighbors');out[k]=yt[ix]
            if m.all():need(np.array_equal(out[DTW[0]],out[DTW[1]]),'Clean DTW parity')
            return out
        return predict
    model=make_external(group);model.fit(xt[:,None,:],yt)
    if group==EXTERNAL[0]:
        sc,clf=linear_model(large_transform(model,xt),yt)
        return lambda raw,m:{group:clf.predict(sc.transform(large_transform(model,interpolate(raw,m,False)[0])))}
    return lambda raw,m:{group:model.predict(interpolate(raw,m,False)[0][:,None,:])}

def evaluate(name,group,xt,yt,xv,yv,conditions=CONDS,cache=None):
    t=time.perf_counter();predict=fit_group(group,xt,yt);fit_seconds=time.perf_counter()-t
    keys=CORE if group=='core' else DTW if group=='dtw' else (group,);rows=[];base={}
    for mech,pct,rep in conditions:
        predictions={k:[] for k in keys};dig=hashlib.sha256();seconds=0.;nmiss=0
        for start in range(0,len(xv),BATCH):
            x=xv[start:start+BATCH];m,h=masks(x,name,mech,pct,rep,start,cache);dig.update(h.encode());nmiss+=int((~m).sum());raw=np.where(m,x,np.nan)
            t=time.perf_counter();pred=predict(raw,m);seconds+=time.perf_counter()-t
            need(set(pred)==set(keys),'Unexpected method outputs')
            for k in keys:
                p=np.asarray(pred[k]);need(p.shape==(len(x),) and set(p)<=set(yt),'Invalid predictions');predictions[k].append(p)
        for k in keys:
            p=np.concatenate(predictions[k]);s=score(yv,p)
            if pct==0:base[k]=s['macro_f1']
            rows.append(dict(dataset=name,method=k,mechanism=mech,requested_pct=pct,replicate=rep,n_train=len(yt),n_test=len(yv),series_length=xv.shape[1],mask_sha256=dig.hexdigest() if pct else '',realized_pct=100*nmiss/xv.size,**s,macro_f1_drop=base[k]-s['macro_f1'],group_fit_seconds=fit_seconds,group_predict_seconds=seconds))
    return rows

def validate_rows(rows,name,keys):
    need(len(rows)==len(keys)*len(CONDS),'Wrong checkpoint row count')
    expected={(k,m,p,r) for k in keys for m,p,r in CONDS}
    need({(r['method'],r['mechanism'],r['requested_pct'],r['replicate']) for r in rows}==expected and all(r['dataset']==name for r in rows),'Wrong checkpoint keys')
    for r in rows:need(all(np.isfinite(r[k]) and 0<=r[k]<=1 for k in METRICS),'Invalid metrics')

def aggregate(rows,sel):
    by=defaultdict(list);seen={};meta={r['dataset']:r for r in sel}
    for r in rows:
        d,k,m,p,b=(r[a] for a in ('dataset','method','mechanism','requested_pct','replicate'))
        maskkey=(d,m,p,b);h=r['mask_sha256'];need(maskkey not in seen or seen[maskkey]==h,'Methods received different masks');seen[maskkey]=h
        need(r['n_train']==meta[d]['n_train'] and r['n_test']==meta[d]['n_test'],'Dataset count mismatch')
        by[d,k,m,p].append(r)
    dataset=[]
    for (d,k,m,p),rr in sorted(by.items()):
        need(len(rr)==(5 if p else 1) and len({r['replicate'] for r in rr})==len(rr),'Incomplete replicates')
        dataset.append(dict(dataset=d,family=meta[d]['family'],method=k,mechanism=m,requested_pct=p,**{a:statistics.fmean(r[a] for r in rr) for a in (*METRICS,'macro_f1_drop')}))
    glob=[];ranks={};special={d for d,r in meta.items() if r['dtw_eligible']}
    for scope,names,methods in [('all88',set(meta),METHODS),('dtw_matched',special,METHODS+DTW)]:
        if not names:continue
        rank=[]
        for k in methods:
            for m,p in [('clean',0)]+[(m,p) for m in MECHANISMS for p in RATES]:
                rr=[r for r in dataset if r['dataset'] in names and r['method']==k and r['mechanism']==m and r['requested_pct']==p]
                need(len(rr)==len(names),'Incomplete matched group')
                glob.append(dict(scope=scope,method=k,mechanism=m,requested_pct=p,n_datasets=len(names),**{a:statistics.fmean(r[a] for r in rr) for a in (*METRICS,'macro_f1_drop')}))
            rr=[r for r in glob if r['scope']==scope and r['method']==k and r['requested_pct']>0]
            rank.append(dict(method=k,mean_macro_f1=statistics.fmean(r['macro_f1'] for r in rr),mean_balanced_accuracy=statistics.fmean(r['balanced_accuracy'] for r in rr)))
        ranks[scope]=sorted(rank,key=lambda r:-r['mean_macro_f1'])
    pairs=[]
    for d in sorted(meta):
        vals={k:statistics.fmean(r['macro_f1'] for r in dataset if r['dataset']==d and r['method']==k and r['requested_pct']>0) for k in CORE[:2]}
        pairs.append(dict(dataset=d,family=meta[d]['family'],official_linear=vals[CORE[0]],gap_weighted=vals[CORE[1]],delta=vals[CORE[1]]-vals[CORE[0]]))
    return dataset,glob,ranks,pairs

def inference(pairs):
    d=np.array([r['delta'] for r in pairs]);families=sorted({r['family'] for r in pairs});clusters=[d[[r['family']==f for r in pairs]] for f in families];rng=np.random.default_rng(SEED)
    def signflip(sums):
        obs=abs(sums.sum());count=0
        for _ in range(100):
            signs=rng.integers(0,2,(1000,len(sums)),dtype=np.int8)*2-1;count+=int(np.sum(np.abs(signs@sums)>=obs-1e-12))
        return (count+1)/100001
    p=signflip(d);pf=signflip(np.array([x.sum() for x in clusters]));idx=rng.integers(0,len(d),(10000,len(d)));boot=d[idx].mean(axis=1)
    idx=rng.integers(0,len(clusters),(10000,len(clusters)));sums=np.array([x.sum() for x in clusters]);ns=np.array([len(x) for x in clusters]);bc=sums[idx].sum(axis=1)/ns[idx].sum(axis=1)
    return dict(mean_delta=float(d.mean()),median_delta=float(np.median(d)),wins=int((d>1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),losses=int((d< -1e-12).sum()),dataset_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),dataset_signflip_p=p,family_count=len(clusters),family_cluster_bootstrap_ci95=np.quantile(bc,[.025,.975]).tolist(),family_signflip_p=pf)

def run(root,prepare_only):
    zp,sel,out,cp=plan(root);h=sha(cp);print('Frozen confirmatory manifest:',h,flush=True);print('DTW eligible:',sum(r['dtw_eligible'] for r in sel),flush=True)
    if prepare_only:print('Manifest saved. No TRAIN or TEST series opened.',flush=True);return
    ck=out/'checkpoints';ck.mkdir(exist_ok=True);mark=out/'confirmatory_summary.json'
    if mark.exists():
        s=load(mark);need(s['config_sha256']==h,'Summary config mismatch')
        for fn,v in s['output_sha256'].items():need(sha(out/fn)==v,'Changed output '+fn)
        print(json.dumps(s,indent=2));return
    rows=[];read_train_count=0;read_test_count=0
    with ZipFile(zp) as z:
        ents=defaultdict(list)
        for e in z.infolist():
            if '__MACOSX' not in PurePosixPath(e.filename).parts:ents[PurePosixPath(e.filename).name].append(e)
        for j,r in enumerate(sel,1):
            name=r['dataset'];groups=('core',)+EXTERNAL+(('dtw',) if r['dtw_eligible'] else ());data=None
            for group in groups:
                keys=CORE if group=='core' else DTW if group=='dtw' else (group,);file=ck/(name+'__'+group+'.json')
                if file.exists():
                    saved=load(file);need(saved['config_sha256']==h,'Checkpoint manifest mismatch');rr=saved['rows']
                else:
                    if data is None:
                        arrays=[]
                        for part,n,dtype in [('TRAIN',r['n_train'],np.float32),('TEST',r['n_test'],np.float64)]:
                            members=ents[name+'_'+part+'.ts'];need(len(members)==1,'Missing or duplicate archive member '+name+' '+part);a=list(read_train(z,members[0],r['series_length']));need(len(a)==n,'Archive count mismatch');arrays.extend([np.asarray([x for x,y in a],dtype=dtype),np.asarray([y for x,y in a])]);del a
                        data=arrays;cache=mask_cache(data[2],name);read_train_count+=r['n_train'];read_test_count+=r['n_test']
                    rr=evaluate(name,group,*data,cache=cache);validate_rows(rr,name,keys);atomic_json(file,dict(config_sha256=h,rows=rr))
                validate_rows(rr,name,keys);rows.extend(rr);print(f'[{j}/88] {name} | {group}: done',flush=True)
    need(len(rows)==61*(88*len(METHODS)+sum(r['dtw_eligible'] for r in sel)*2),'Unexpected total rows')
    dataset,glob,ranks,pairs=aggregate(rows,sel);stats=inference(pairs)
    for name,rr in [('confirmatory_by_replicate.csv',rows),('confirmatory_by_dataset.csv',dataset),('confirmatory_global.csv',glob),('primary_paired.csv',pairs)]:write_csv(out/name,rr)
    files=('confirmatory_config.json','workload_selection.csv','confirmatory_by_replicate.csv','confirmatory_by_dataset.csv','confirmatory_global.csv','primary_paired.csv')
    s=dict(script_version=VERSION,config_sha256=h,confirmatory_verified=True,issues=[],datasets=len(sel),specialist_datasets=sum(r['dtw_eligible'] for r in sel),train_total=sum(r['n_train'] for r in sel),test_total=sum(r['n_test'] for r in sel),train_read_this_run=read_train_count,test_read_this_run=read_test_count,development_series_read=0,rows=len(rows),ranking=ranks,primary=stats,output_sha256={fn:sha(out/fn) for fn in files});atomic_json(mark,s);print(json.dumps(s,indent=2));print('Outputs:',out.resolve())

def local_test():
    x=np.arange(30,dtype=float).reshape(2,15)
    cache=mask_cache(x,'synthetic')
    for m,p,r in CONDS:
        a,h=masks(x,'synthetic',m,p,r);b,j=masks(x,'synthetic',m,p,r,cache=cache);need(np.array_equal(a,b) and h==j and (~a).sum()==2*missing_count(15,p),'Mask test')
    sel=[dict(dataset='a',family='f',n_train=2,n_test=2,dtw_eligible=True),dict(dataset='b',family='g',n_train=2,n_test=2,dtw_eligible=False)]
    rows=[dict(dataset=s['dataset'],method=k,mechanism=m,requested_pct=p,replicate=r,n_train=2,n_test=2,mask_sha256='a',accuracy=.6,balanced_accuracy=.6,macro_f1=.6+(.1 if k=='gap_weighted' and p else 0),macro_f1_drop=0) for s in sel for k in METHODS+(DTW if s['dtw_eligible'] else ()) for m,p,r in CONDS]
    _,_,rank,pairs=aggregate(rows,sel);st=inference(pairs);need(np.isclose(st['mean_delta'],.1) and st['wins']==2 and len(rank['dtw_matched'])==10,'Aggregation test')
    print('Local tests passed: mask determinism/counts, matched aggregation and paired statistics.',flush=True)

def self_test():
    local_test();rng=np.random.default_rng(SEED);xt=rng.normal(size=(20,15)).astype(np.float32);yt=np.array(['a','b']*10);xv=rng.normal(size=(6,15));yv=np.array(['a','b']*3)
    for group in ('core',)+EXTERNAL+('dtw',):
        rr=evaluate('synthetic',group,xt,yt,xv,yv,[('clean',0,-1),('block',80,0),('random',50,4)]);need(len(rr)==3*(4 if group=='core' else 2 if group=='dtw' else 1),'Smoke test rows');print('Integration test passed:',group,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));a=p.add_mutually_exclusive_group();a.add_argument('--prepare',action='store_true');a.add_argument('--self-test',action='store_true');a.add_argument('--local-test',action='store_true');args=p.parse_args();numba.set_num_threads(JOBS)
    with threadpool_limits(limits=JOBS):
        if args.local_test:local_test()
        elif args.self_test:self_test()
        else:run(args.root,args.prepare)
if __name__=='__main__':main()
