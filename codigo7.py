"""Stage 07: analytic tests and paired diagnostic of masked convolution.
Development TRAIN only; uses verified stage 05 sample, masks, and dilations.
Not a full MiniROCKET transformation (no padding, learned bias or classifier).
Requires NumPy in the existing .venv. Keep codigo3/5/6 unchanged.
"""
import argparse, hashlib, itertools, json, math, platform, statistics, sys, time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
from codigo3 import read_train
from codigo5 import (need, sha, load, read_csv, write_csv, rng_for, observed_masks,
                     missing_count, diagnostic_dilations, MECHANISMS)
from codigo6 import verify, atomic_json

VERSION='1.0'; RATES=(20,50,80); REPS=2; WINDOW_CAP=24
P=np.zeros((9,84),dtype=np.float64)
for k,idx in enumerate(itertools.combinations(range(9),3)): P[list(idx),k]=1
N=1-P; W=2*P-N
METHODS=('zero','observed_mean','linear','partial','balanced')

def operator(v,m):
    """Observed-only patches (missing = NaN); output invalid responses as NaN."""
    v=np.asarray(v,dtype=np.float64); m=np.asarray(m,dtype=bool)
    need(v.ndim==2 and v.shape==m.shape and v.shape[1]==9,'Invalid patch shape')
    need(np.isfinite(v[m]).all() and np.isnan(v[~m]).all(),'Invalid observed-only patch')
    a=m.astype(np.float64); x=np.where(m,v,0.)
    p=a@P; n=a@N; valid=(p>0)&(n>0)
    pos=np.divide(x@P,p,out=np.zeros_like(p),where=p>0)
    neg=np.divide(x@N,n,out=np.zeros_like(n),where=n>0)
    balanced=np.where(valid,6*(pos-neg),np.nan)
    q=np.divide(.5*p*n,p+n,out=np.zeros_like(p),where=(p+n)>0)
    raw=x@W
    partial=np.divide(9*raw,p+n,out=np.zeros_like(raw),where=(p+n)>0)
    return balanced,q,valid,raw,partial

def self_test():
    masks=np.array([[(b>>j)&1 for j in range(9)] for b in range(512)],dtype=bool)
    x=np.array([1.,-2.,5.,.3,8.,-1.,4.,2.,-3.]); X=np.broadcast_to(x,masks.shape)
    v=np.where(masks,X,np.nan); z,q,valid,raw,partial=operator(v,masks)
    full=x@W
    need(valid[-1].all() and np.allclose(z[-1],full) and np.allclose(q[-1],1),'Clean equivalence')
    need(not valid[0].any() and np.isnan(z[0]).all() and (q[0]==0).all(),'Empty patch handling')
    need(np.array_equal(valid,q>0) and np.all((q>=0)&(q<=1)),'Support bounds')
    # Independent scalar reference for all 43,008 mask/kernel pairs.
    for i,m in enumerate(masks):
        for k in range(84):
            pp=m&(P[:,k]>0); nn=m&(N[:,k]>0); a=int(pp.sum()); b=int(nn.sum())
            need(valid[i,k]==bool(a and b),'Validity mismatch')
            if a and b:
                need(math.isclose(z[i,k],6*(x[pp].mean()-x[nn].mean()),abs_tol=1e-12),'Scalar operator mismatch')
                need(math.isclose(q[i,k],.5/(1/a+1/b),abs_tol=1e-12),'Scalar support mismatch')
    shifted=operator(np.where(masks,X+23.4,np.nan),masks)[0]
    need(np.allclose(shifted,z,equal_nan=True,atol=1e-11),'Translation invariance')
    scaled=operator(np.where(masks,-2.5*X,np.nan),masks)[0]
    need(np.allclose(scaled,-2.5*z,equal_nan=True,atol=1e-11),'Scale equivariance')
    constant=operator(np.where(masks,3.,np.nan),masks)[0]
    need(np.allclose(constant[valid],0),'Constant cancellation')
    # For each fixed observed count, uniform masks conditional on validity.
    for k in range(84):
        for count in range(2,10):
            sel=(masks.sum(axis=1)==count)&valid[:,k]
            need(sel.any() and math.isclose(z[sel,k].mean(),full[k],abs_tol=1e-11),'Conditional uniform-mask mean')
    print('Self-test passed: 43008 mask/kernel pairs; clean, empty, invariance, scale, support and conditional uniform-mask expectation.',flush=True)

def windows_for(x,name,index):
    n=len(x); result=[]
    for d in diagnostic_dilations(n):
        starts=sorted(rng_for('stage07_windows',name,index,d).sample(range(n-8*d),min(WINDOW_CAP,n-8*d)))
        idx=np.asarray(starts)[:,None]+d*np.arange(9)[None,:]
        result.append((d,idx,x[idx]@W))
    return result

def accumulate_signal(raw_values,name,index,agg,digest):
    x=np.asarray(raw_values,dtype=np.float64); sd=float(x.std()); need(sd>0 and math.isfinite(sd),'Constant or invalid diagnostic signal')
    windows=windows_for(x,name,index); n=len(x); count=0
    for rep in range(REPS):
        for mechanism in MECHANISMS:
            for pct,bits in observed_masks(raw_values,name,'TRAIN',index,rep,mechanism,RATES):
                count+=1; need(bits.bit_count()==n-missing_count(n,pct),'Mask count error')
                digest.update(json.dumps([name,index,rep,mechanism,pct,hex(bits)],separators=(',',':')).encode()+b'\n')
                m=np.fromiter(((bits>>j)&1 for j in range(n)),dtype=bool,count=n)
                v=np.where(m,x,np.nan); i=np.flatnonzero(m)
                mean=np.where(m,v,v[m].mean()); linear=np.interp(np.arange(n),i,v[i])
                for d,idx,truth in windows:
                    z,q,valid,zero,partial=operator(v[idx],m[idx])
                    methods=(zero,mean[idx]@W,linear[idx]@W,partial,z)
                    # Every method evaluated on exactly the same valid kernel/windows.
                    for method,estimate in zip(METHODS,methods):
                        r=agg[mechanism,pct,d,method]; r[0]+=truth.size; r[1]+=int(valid.sum()); r[2]+=float(q.sum())
                        err=(estimate[valid]-truth[valid])/sd
                        r[3]+=float(np.abs(err).sum()); r[4]+=float(np.square(err).sum()); r[5]+=float(err.sum())
    return count

def summarize(agg,name):
    rows=[]
    for (mech,pct,d,method),(total,valid,q,ae,se,bias) in sorted(agg.items()):
        need(total>0 and 0<=valid<=total and -1e-8<=q<=valid+1e-8,'Invalid support counters')
        rows.append(dict(dataset=name,mechanism=mech,requested_pct=pct,dilation=d,method=method,kernel_windows=int(total),valid_kernel_windows=int(valid),valid_fraction=valid/total,mean_support=q/total,normalized_mae=ae/valid if valid else '',normalized_mse=se/valid if valid else '',normalized_bias=bias/valid if valid else ''))
    return rows

def reduce_rows(rows,keys):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in keys)].append(r)
    result=[]
    for key,rr in sorted(groups.items()):
        usable=[r for r in rr if r['normalized_mae']!='']; m=len(usable)
        row=dict(zip(keys,key)); row.update(n_units=len(rr),n_units_with_valid=m,valid_fraction=statistics.fmean(r['valid_fraction'] for r in rr),mean_support=statistics.fmean(r['mean_support'] for r in rr))
        for field in ('normalized_mae','normalized_mse','normalized_bias'):
            row[field]=statistics.fmean(r[field] for r in usable) if m else ''
        result.append(row)
    return result

def diagnostic_test():
    a=defaultdict(lambda:[0]*6); h=hashlib.sha256(); x=[math.sin(i*.2) for i in range(30)]
    need(accumulate_signal(x,'synthetic',0,a,h)==24,'Incorrect diagnostic mask count')
    rows=summarize(a,'synthetic'); by=reduce_rows(rows,('dataset','mechanism','requested_pct','method'))
    need(len(by)==60,'Diagnostic grouping mismatch')
    for r in rows: need(0<=r['valid_fraction']<=1,'Diagnostic coverage error')
    print('Diagnostic pipeline self-test passed.',flush=True)

def run(root):
    zp,dev,folds,ps,ms=verify(root)
    pilot=root/'resultados/06_minirocket_piloto'; s=load(pilot/'pilot_summary.json')
    need(s['pilot_verified'] and not s['issues'] and s['rows']==888 and s['test_series_read']==0 and s['confirmatory_series_read']==0,'Invalid pilot')
    for f,h in s['output_sha256'].items(): need(sha(pilot/f)==h,f'Pilot modified: {f}')
    pc=load(pilot/'pilot_config.json'); need(pc['archive_sha256']==ps['archive_sha256'] and pc['protocol_sha256']==ms['protocol_summary_sha256'],'Pilot protocol mismatch')
    need(sha(root/'codigo6.py')==pc['script_sha256'] and sha(root/'codigo3.py')==pc['reader_sha256'],'Prior script changed')
    source=root/'resultados/05_mascaras'; sample=defaultdict(dict)
    for r in read_csv(source/'audit_sample.csv'):
        name=r['dataset']; i=int(r['train_index']); need(i not in sample[name],'Duplicate sample'); sample[name][i]=r['label']
    need(set(sample)=={r['dataset'] for r in dev} and sum(map(len,sample.values()))==ms['audit_series'],'Audit sample mismatch')
    out=root/'resultados/07_operador'; out.mkdir(parents=True,exist_ok=True)
    cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),archive_sha256=ps['archive_sha256'],protocol_sha256=ms['protocol_summary_sha256'],pilot_summary_sha256=sha(pilot/'pilot_summary.json'),mask_audit_sha256=sha(source/'mask_audit_summary.json'),numpy=np.__version__,python=platform.python_version(),rates_pct=list(RATES),replicates=REPS,window_cap_per_series_dilation=WINDOW_CAP,mechanisms=list(MECHANISMS),methods=list(METHODS),normalization='Diagnostic residual divided by complete-series population SD; not an input to operator or imputer',padding='none; diagnostic dilations from stage 05',comparison='common valid support only; all 84 kernels; sample positions shared across masks and methods',aggregation='pool within dataset/dilation, average available dilations then datasets equally; report support independently',purpose='development diagnostic; not classifier performance')
    cp=out/'operator_config.json'; marker=out/'operator_summary.json'
    if cp.exists(): need(load(cp)==cfg,'Configuration changed; do not mix runs')
    else: atomic_json(cp,cfg)
    if marker.exists():
        old=load(marker); need(old['operator_verified'] and old['config_sha256']==sha(cp),'Existing output mismatch')
        for f,h in old['output_sha256'].items(): need(sha(out/f)==h,f'Changed output {f}')
        print(json.dumps(old,indent=2)); return
    rows=[]; count=0; selected=0; masks=0; digest=hashlib.sha256()
    with ZipFile(zp) as z:
        entries=defaultdict(list)
        for e in z.infolist():
            base=PurePosixPath(e.filename).name
            if base.lower().endswith('_train.ts') and '__MACOSX' not in PurePosixPath(e.filename).parts: entries[base[:-9]].append(e)
        for j,r in enumerate(sorted(dev,key=lambda a:a['dataset']),1):
            name=r['dataset']; n=int(r['n_train']); length=int(r['series_length']); a=defaultdict(lambda:[0]*6); seen=0; used=0
            need(len(entries[name])==1 and set(folds[name])==set(range(n)),'TRAIN entry/folds mismatch')
            for i,(x,label) in enumerate(read_train(z,entries[name][0],length)):
                need(i in folds[name] and folds[name][i][0]==label,'TRAIN labels mismatch'); seen+=1
                if i in sample[name]:
                    need(sample[name][i]==label,'Sample label mismatch'); used+=1; masks+=accumulate_signal(x,name,i,a,digest)
            need(seen==n and used==len(sample[name]),'TRAIN or sample count mismatch'); count+=seen; selected+=used
            rows.extend(summarize(a,name)); print(f'[{j}/24] {name}: {used} series evaluated',flush=True)
    need(count==ps['development_train'] and selected==ms['audit_series'] and masks==selected*REPS*len(RATES)*len(MECHANISMS),'Unexpected counts')
    by=reduce_rows(rows,('dataset','mechanism','requested_pct','method')); glob=reduce_rows(by,('mechanism','requested_pct','method'))
    need(len(by)==24*len(RATES)*len(MECHANISMS)*len(METHODS) and all(r['n_units']==24 for r in glob),'Incomplete results')
    for f,data in [('operator_by_dilation.csv',rows),('operator_by_dataset.csv',by),('operator_global.csv',glob)]: write_csv(out/f,data)
    result=dict(script_version=VERSION,config_sha256=sha(cp),operator_verified=True,issues=[],analytic_mask_kernel_pairs=43008,development_train_read=count,audit_series=selected,mask_realizations=masks,mask_stream_sha256=digest.hexdigest(),confirmatory_series_read=0,test_series_read=0,global_at_50pct=[r for r in glob if r['requested_pct']==50],output_sha256={f:sha(out/f) for f in ('operator_config.json','operator_by_dilation.csv','operator_by_dataset.csv','operator_global.csv')})
    atomic_json(marker,result); print(json.dumps(result,indent=2)); print('Outputs:',out.resolve())

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    try:
        self_test(); diagnostic_test()
        if not args.self_test: run(args.root)
    except (ValueError,KeyError,OSError,ArithmeticError,ImportError) as e: p.exit(1,f'ERROR: {e}\nStage 07 incomplete; earlier outputs unchanged.\n')
if __name__=='__main__': main()
