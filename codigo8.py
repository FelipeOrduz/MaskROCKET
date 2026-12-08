"""Stage 08: matched PPV/pooling ablation on development TRAIN fold 0.
Controlled unpadded MiniROCKET-inspired transform, NOT official aeon MiniRocket.
No TEST or confirmatory signals. Keep stages 1-7 unchanged.
"""
import argparse, hashlib, itertools, json, math, platform, statistics, time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np
import numba
import sklearn
from numba import njit, prange
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from threadpoolctl import threadpool_limits
from codigo3 import read_train
from codigo5 import need, sha, load, read_csv, write_csv, observed_masks, missing_count, MECHANISMS
from codigo6 import verify, atomic_json, score

VERSION='1.0'; SEED=2026; FOLD=0; REP=0; RATES=(20,50,80); ALPHA=1.
POS=np.array(list(itertools.combinations(range(9),3)),dtype=np.int64)
QUANTILES=(.2,.4,.6,.8)
METHODS=('linear_all','linear_valid','linear_weighted','balanced_valid','balanced_weighted')

def dilations(n):
    maximum=(n-1)//8
    need(maximum>=1,'Series shorter than kernel')
    return np.unique(np.array([1,round(math.sqrt(maximum)),maximum],dtype=np.int64))

def fit_bias(x,ds):
    # Only clean fitting rows. Deterministic subset of at most 32 rows and 32 windows per dilation.
    rng=np.random.default_rng(SEED)
    ix=np.sort(rng.choice(len(x),size=min(32,len(x)),replace=False))
    w=-np.ones((9,84),dtype=np.float64)
    for k,p in enumerate(POS): w[p,k]=2.
    biases=[]
    for d in ds:
        L=x.shape[1]-8*d
        starts=np.unique(np.linspace(0,L-1,min(32,L),dtype=np.int64))
        patches=x[ix][:,starts[:,None]+d*np.arange(9)[None,:]].reshape(-1,9)
        biases.append(np.quantile(patches@w,QUANTILES,axis=0).T)
    return np.ascontiguousarray(biases,dtype=np.float64)

@njit(parallel=True)
def features(x,m,lin,ds,bias,pos,fallback):
    # x is observed-only with zero placeholders; lin is interpolated solely from observed samples.
    # Output: five methods, shared feature dimension, plus coverage diagnostics.
    ns,n=x.shape; nf=len(ds)*84*4
    out=np.empty((5,ns,nf),dtype=np.float32)
    support=np.empty((ns,2),dtype=np.float64)
    for i in prange(ns):
        valid_total=0; support_total=0.; total=0
        for a in range(len(ds)):
            d=ds[a]; L=n-8*d
            acc=np.zeros((5,84,4),dtype=np.float64)
            counts=np.zeros(84,dtype=np.int64); qs=np.zeros(84,dtype=np.float64)
            for t in range(L):
                sx=0.; sl=0.; obs=0
                for j in range(9):
                    k=t+j*d; sx+=x[i,k]; sl+=lin[i,k]; obs+=int(m[i,k])
                for k in range(84):
                    j0=t+pos[k,0]*d; j1=t+pos[k,1]*d; j2=t+pos[k,2]*d
                    zl=3.*(lin[i,j0]+lin[i,j1]+lin[i,j2])-sl
                    p=int(m[i,j0])+int(m[i,j1])+int(m[i,j2]); neg=obs-p
                    valid=p>0 and neg>0
                    if valid:
                        sp=x[i,j0]+x[i,j1]+x[i,j2]
                        zb=zl if obs==9 else 6.*(sp/p-(sx-sp)/neg)
                        q=.5*p*neg/(p+neg)
                        counts[k]+=1; qs[k]+=q
                    for b in range(4):
                        hit=zl>bias[a,k,b]
                        if hit: acc[0,k,b]+=1.
                        if valid:
                            if hit:
                                acc[1,k,b]+=1.;acc[2,k,b]+=q
                            if zb>bias[a,k,b]:
                                acc[3,k,b]+=1.;acc[4,k,b]+=q
            for k in range(84):
                valid_total+=counts[k];support_total+=qs[k];total+=L
                for b in range(4):
                    j=(a*84+k)*4+b
                    out[0,i,j]=acc[0,k,b]/L
                    for h in range(1,5):
                        den=counts[k] if h==1 or h==3 else qs[k]
                        out[h,i,j]=acc[h,k,b]/den if den>0 else fallback[j]
        support[i,0]=valid_total/total; support[i,1]=support_total/total
    return out,support

def extract(v,m,ds,bias,fallback):
    v=np.asarray(v,dtype=np.float64); m=np.asarray(m,dtype=bool)
    need(v.shape==m.shape and v.ndim==2 and m.any(axis=1).all(),'Invalid mask shape or empty series')
    need(np.isfinite(v[m]).all() and np.isnan(v[~m]).all(),'Expected observed-only input')
    z=np.where(m,v,0.); lin=np.empty_like(z)
    for i in range(len(v)):
        ix=np.flatnonzero(m[i]); lin[i]=np.interp(np.arange(v.shape[1]),ix,v[i,ix])
    f,s=features(z,m,lin,ds,bias,POS,fallback)
    need(np.isfinite(f).all() and np.all((f>=0)&(f<=1)) and np.all((s>=0)&(s<=1)),'Invalid features/support')
    return f,s

def clean_features(x,ds,bias):
    f,s=extract(x,np.ones_like(x,dtype=bool),ds,bias,np.zeros(bias.size))
    need(np.allclose(f,f[0],atol=1e-7,rtol=0) and np.allclose(s,1),'Clean feature equivalence failed')
    return f[0]

def scalar_reference(v,m,ds,bias,fallback):
    # Independent slow reference for self-test only.
    i=np.flatnonzero(m); lin=np.interp(np.arange(len(v)),i,v[i]); res=[]
    for a,d in enumerate(ds):
        idx=np.arange(len(v)-8*d)[:,None]+d*np.arange(9)[None,:]
        for k,p in enumerate(POS):
            neg=np.setdiff1d(np.arange(9),p); w=np.full(9,-1.);w[p]=2.
            z=lin[idx]@w; mp=m[idx][:,p];mn=m[idx][:,neg];valid=mp.any(axis=1)&mn.any(axis=1)
            n1=mp[valid].sum(axis=1);n2=mn[valid].sum(axis=1);q=.5*n1*n2/(n1+n2)
            xx=v[idx][valid]; zp=xx[:,p];zn=xx[:,neg]
            bal=6*(np.nansum(zp,axis=1)/n1-np.nansum(zn,axis=1)/n2)
            for b in range(4):
                t=bias[a,k,b]; j=(a*84+k)*4+b; base=np.mean(z>t)
                if valid.any(): res.append([base,np.mean(z[valid]>t),np.average(z[valid]>t,weights=q),np.mean(bal>t),np.average(bal>t,weights=q)])
                else:res.append([base]+[fallback[j]]*4)
    return np.array(res).T

def self_test():
    rng=np.random.default_rng(SEED); x=rng.normal(size=(12,37)); ds=dilations(x.shape[1]); b=fit_bias(x,ds); f=clean_features(x,ds,b); fb=f.mean(axis=0)
    m=rng.random(x.shape)>.5;m[:,0]=True;m[0]=False;m[0,0]=True
    v=np.where(m,x,np.nan); ff,s=extract(v,m,ds,b,fb)
    for i in (0,1,2): need(np.allclose(ff[:,i],scalar_reference(v[i],m[i],ds,b,fb),atol=1e-7,rtol=0),'Scalar PPV reference mismatch')
    need(np.allclose(ff[1:,0],fb) and np.allclose(s[0],0),'Fallback failed')
    # Shift both clean-calibrated thresholds unchanged: zero-sum unpadded kernels cancel constant.
    shifted,_=extract(np.where(m,x+19,np.nan),m,ds,b,fb)
    need(np.allclose(shifted,ff,atol=1e-7,rtol=0),'Shift invariance failed')
    y=np.repeat(['a','b'],6);sc=StandardScaler(with_mean=False).fit(f); clf=RidgeClassifier(alpha=ALPHA,solver='lsqr').fit(sc.transform(f),y)
    need(len(clf.predict(sc.transform(ff[4])))==12,'Classifier smoke test failed')
    print('Self-test passed: scalar reference, clean equivalence, fallback, shift invariance, feature bounds and classifier.',flush=True)

def dataset_run(name,signals,labels,foldmap,pilot_hashes):
    X=np.asarray(signals,dtype=np.float64);y=np.asarray(labels); ids=np.arange(len(y));val=np.array([foldmap[int(i)][1]==FOLD for i in ids]);tr=~val
    need(tr.any() and val.any() and set(y[tr])==set(y[val]),'Invalid fold classes')
    ds=dilations(X.shape[1]);t=time.perf_counter(); b=fit_bias(X[tr],ds);fc=clean_features(X[tr],ds,b);fallback=fc.mean(axis=0);sc=StandardScaler(with_mean=False).fit(fc);clf=RidgeClassifier(alpha=ALPHA,solver='lsqr').fit(sc.transform(fc),y[tr]);fit_sec=time.perf_counter()-t
    xv=X[val];yv=y[val];idx=ids[val];clean=clean_features(xv,ds,b); pred=clf.predict(sc.transform(clean));base=score(yv,pred)
    common=dict(dataset=name,validation_fold=FOLD,n_fit=int(tr.sum()),n_validation=int(val.sum()),series_length=X.shape[1],n_features=b.size,dilations=';'.join(map(str,ds)),fit_seconds=fit_sec)
    rows=[]
    for method in METHODS: rows.append(dict(**common,mechanism='clean',requested_pct=0,method=method,mask_sha256='',**base,macro_f1_drop=0.,feature_mae=0.,prediction_agreement=1.,valid_fraction=1.,mean_support=1.,shared_extract_seconds=0.))
    for mech in MECHANISMS:
        generated=[dict(observed_masks(signals[int(i)],name,'TRAIN',int(i),REP,mech,RATES)) for i in idx]
        for pct in RATES:
            h=hashlib.sha256();m=np.empty(xv.shape,dtype=bool)
            for j,i in enumerate(idx):
                bits=generated[j][pct];n=X.shape[1];need(bits.bit_count()==n-missing_count(n,pct),'Mask count mismatch')
                h.update(json.dumps([name,int(i),REP,mech,pct,hex(bits)],separators=(',',':')).encode()+b'\n');m[j]=[(bits>>k)&1 for k in range(n)]
            mh=h.hexdigest();need(mh==pilot_hashes[mech,pct],f'{name}: mask differs from stage 06')
            t=time.perf_counter();ff,s=extract(np.where(m,xv,np.nan),m,ds,b,fallback);sec=time.perf_counter()-t
            for k,method in enumerate(METHODS):
                pp=clf.predict(sc.transform(ff[k]));metrics=score(yv,pp)
                rows.append(dict(**common,mechanism=mech,requested_pct=pct,method=method,mask_sha256=mh,**metrics,macro_f1_drop=base['macro_f1']-metrics['macro_f1'],feature_mae=float(np.abs(ff[k]-clean).mean()),prediction_agreement=float(np.mean(pp==pred)),valid_fraction=float(s[:,0].mean()),mean_support=float(s[:,1].mean()),shared_extract_seconds=sec))
    return rows

def run(root,jobs):
    zp,dev,folds,ps,ms=verify(root); base=root/'resultados'; pilot=base/'06_minirocket_piloto'; op=base/'07_operador'
    p=load(pilot/'pilot_summary.json');o=load(op/'operator_summary.json')
    for folder,s,key in [(pilot,p,'pilot_verified'),(op,o,'operator_verified')]:
        need(s[key] and not s['issues'] and s['test_series_read']==s['confirmatory_series_read']==0,'Prior stage not verified')
        for f,h in s['output_sha256'].items():need(sha(folder/f)==h,f'Changed prior output: {f}')
    pc=load(pilot/'pilot_config.json');oc=load(op/'operator_config.json')
    need(pc['archive_sha256']==ps['archive_sha256']==oc['archive_sha256'],'Prior archive mismatch')
    need(oc['pilot_summary_sha256']==sha(pilot/'pilot_summary.json'),'Operator/pilot mismatch')
    need(sha(root/'codigo6.py')==pc['script_sha256'] and sha(root/'codigo3.py')==pc['reader_sha256'] and sha(root/'codigo7.py')==oc['script_sha256'],'Prior script mismatch')
    hashes=defaultdict(dict)
    for r in read_csv(pilot/'pilot_by_dataset.csv'):
        if r['imputer']=='linear': hashes[r['dataset']][r['mechanism'],int(r['requested_pct'])]=r['mask_sha256']
    need(set(hashes)=={r['dataset'] for r in dev} and all(len(a)==12 for a in hashes.values()),'Pilot hashes incomplete')
    out=base/'08_pooling';out.mkdir(parents=True,exist_ok=True); ck=out/'checkpoints';ck.mkdir(exist_ok=True)
    cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),archive_sha256=ps['archive_sha256'],protocol_sha256=ms['protocol_summary_sha256'],pilot_summary_sha256=sha(pilot/'pilot_summary.json'),operator_summary_sha256=sha(op/'operator_summary.json'),python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,sklearn=sklearn.__version__,jobs=jobs,seed=SEED,fold=FOLD,replicate=REP,rates=list(RATES),mechanisms=list(MECHANISMS),methods=list(METHODS),alpha=ALPHA,kernels=84,quantiles=list(QUANTILES),dilations='unique(1, round(sqrt(max)), max); max=(length-1)//8',padding='none',bias_fit='up to 32 fitting series x 32 windows per dilation',fallback='clean fitting feature mean',training='one clean fitted scaler and classifier shared by all variants',timing='shared five-method extraction only; not per-method latency',purpose='exploratory paired PPV ablation, not official MiniROCKET reproduction or confirmatory test')
    cp=out/'pooling_config.json'; marker=out/'pooling_summary.json'
    if cp.exists():need(load(cp)==cfg,'Changed config: use same jobs and environment, or preserve old output separately')
    else:atomic_json(cp,cfg)
    if marker.exists():
        old=load(marker);need(old['pooling_verified'] and old['config_sha256']==sha(cp),'Summary mismatch')
        for f,h in old['output_sha256'].items():need(sha(out/f)==h,f'Changed output {f}')
        print(json.dumps(old,indent=2));return
    rows=[]; read=0; nval=0
    with ZipFile(zp) as z:
        entries=defaultdict(list)
        for e in z.infolist():
            name=PurePosixPath(e.filename).name
            if name.lower().endswith('_train.ts') and '__MACOSX' not in PurePosixPath(e.filename).parts:entries[name[:-9]].append(e)
        for j,r in enumerate(sorted(dev,key=lambda a:a['dataset']),1):
            name=r['dataset'];n=int(r['n_train']);length=int(r['series_length']);f=ck/(name+'.json')
            if f.exists():
                saved=load(f);need(saved['config_sha256']==sha(cp),'Checkpoint mismatch');rr=saved['rows']
            else:
                need(len(entries[name])==1 and set(folds[name])==set(range(n)),'Invalid TRAIN or folds')
                data=list(read_train(z,entries[name][0],length));need(len(data)==n and all(y==folds[name][i][0] for i,(_,y) in enumerate(data)),'TRAIN labels mismatch');read+=n
                rr=dataset_run(name,[x for x,_ in data],[y for _,y in data],folds[name],hashes[name]);atomic_json(f,dict(config_sha256=sha(cp),rows=rr))
            expected={(m,p,k) for m in MECHANISMS for p in RATES for k in METHODS}|{('clean',0,k) for k in METHODS}
            need(len(rr)==len(expected) and {(a['mechanism'],a['requested_pct'],a['method']) for a in rr}==expected and all(a['dataset']==name for a in rr),'Incomplete checkpoint')
            rows.extend(rr);nval+=rr[0]['n_validation'];print(f'[{j}/24] {name}: clean Macro-F1 {rr[0]["macro_f1"]:.4f}',flush=True)
    groups=defaultdict(list)
    for r in rows:groups[r['mechanism'],r['requested_pct'],r['method']].append(r)
    glob=[]; metrics=('accuracy','balanced_accuracy','macro_f1','macro_f1_drop','feature_mae','prediction_agreement','valid_fraction','mean_support')
    for (m,p,k),rr in sorted(groups.items()):
        need(len(rr)==24,'Incomplete group');glob.append(dict(mechanism=m,requested_pct=p,method=k,n_datasets=24,**{a:statistics.fmean(r[a] for r in rr) for a in metrics}))
    need(len(rows)==1560 and nval==p_summary_validation(pilot),'Unexpected row or validation count')
    write_csv(out/'pooling_by_dataset.csv',rows);write_csv(out/'pooling_global.csv',glob)
    res=dict(script_version=VERSION,config_sha256=sha(cp),pooling_verified=True,issues=[],development_datasets=24,development_train_read_this_run=read,validation_series=nval,confirmatory_series_read=0,test_series_read=0,rows=len(rows),clean_global=[r for r in glob if r['requested_pct']==0],global_at_50pct=[r for r in glob if r['requested_pct']==50],output_sha256={f:sha(out/f) for f in ('pooling_config.json','pooling_by_dataset.csv','pooling_global.csv')})
    atomic_json(marker,res);print(json.dumps(res,indent=2));print('Outputs:',out.resolve())

def p_summary_validation(pilot):return load(pilot/'pilot_summary.json')['validation_series']

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    try:
        need(1<=a.jobs<=numba.config.NUMBA_NUM_THREADS,'Invalid jobs count');numba.set_num_threads(a.jobs)
        with threadpool_limits(limits=a.jobs):
            self_test()
            if not a.self_test:run(a.root,a.jobs)
    except (ValueError,KeyError,OSError,ArithmeticError,ImportError) as e:ap.exit(1,f'ERROR: {e}\nStage 08 incomplete; previous stages unchanged.\n')
if __name__=='__main__':main()
