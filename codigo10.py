"""Stage 10: integrate mask-aware PPV with the fitted aeon 1.4.0 MiniRocket.
Development only. Same 1008 official features, five frozen folds, masks and ridge.
Reference implementation: aeon v1.4.0, _minirocket.py (BSD-3-Clause),
https://github.com/aeon-toolkit/aeon/blob/v1.4.0/aeon/transformations/collection/convolution_based/_minirocket.py
The weighting code below is independent; no changes to the installed package.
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
from threadpoolctl import threadpool_limits
from codigo3 import read_train
from codigo5 import need, sha, load, read_csv, write_csv, observed_masks, missing_count, MECHANISMS
from codigo6 import verify, atomic_json, score
from codigo9 import prepare
from codigo8 import POS

VERSION='1.0'; SEED=2026; FEATURES=1008; ALPHA=1.; RATES=(20,50,80); FOLDS=tuple(range(5))
METHODS=('official_linear','support_valid','support_weighted','gap_weighted')

@njit(parallel=True, fastmath=True)
def weighted_features(lin, mask, u, ds, counts, biases, pos, fallback):
    """Return unweighted parity control and three weighted variants.
    Padding is structural zero, not missing data. For support use only in-domain
    taps, normalize relative to full in-domain support; if one sign is absent
    geometrically, use observed fraction. No observed in-domain tap => q=0.
    Gap proxy uses u=0 outside domain and the original 18*d^2 denominator.
    """
    ns,n=lin.shape; out=np.empty((4,ns,biases.size),np.float32)
    for i in prange(ns):
        offset=0
        for a in range(len(ds)):
            d=ds[a]; pad=4*d; nb=counts[a]
            # Construct shifted float32 vectors; preserve aeon's summation order.
            alpha=-lin[i].copy(); gamma=np.zeros((9,n),np.float32)
            gamma[4]=np.float32(3)*lin[i]
            present=np.zeros((9,n),np.int32); inside=np.zeros((9,n),np.int32)
            gu=np.zeros((9,n),np.float64)
            for j in range(9):
                shift=(j-4)*d
                for t in range(n):
                    ix=t+shift
                    if 0<=ix<n:
                        inside[j,t]=1;present[j,t]=int(mask[i,ix]);gu[j,t]=u[i,ix]
                        if j!=4: gamma[j,t]=np.float32(3)*lin[i,ix]
                if j!=4:
                    if shift<0: alpha[-shift:]=alpha[-shift:]-lin[i,:n+shift]
                    else: alpha[:n-shift]=alpha[:n-shift]-lin[i,shift:]
            tot=inside.sum(axis=0); obs=present.sum(axis=0); us=gu.sum(axis=0)
            for k in range(84):
                p0,p1,p2=pos[k]; c=alpha+gamma[p0]+gamma[p1]+gamma[p2]
                start=0; end=n
                if (a+k)%2==1: start=pad;end=n-pad
                den=np.zeros(4,np.float64); acc=np.zeros((4,nb),np.float64)
                for t in range(start,end):
                    P=inside[p0,t]+inside[p1,t]+inside[p2,t]; N=tot[t]-P
                    p=present[p0,t]+present[p1,t]+present[p2,t]; neg=obs[t]-p
                    q=0.
                    if obs[t]>0:
                        if P==0 or N==0: q=obs[t]/tot[t]
                        elif p>0 and neg>0: q=(p*neg/(p+neg))/(P*N/(P+N))
                    valid=1. if q>0. else 0.
                    g=1./(1.+(us[t]+3.*(gu[p0,t]+gu[p1,t]+gu[p2,t]))/(18.*d*d))
                    den[0]+=1.;den[1]+=valid;den[2]+=q;den[3]+=g
                    for b in range(nb):
                        if c[t]>biases[offset+b]:
                            acc[0,b]+=1.;acc[1,b]+=valid;acc[2,b]+=q;acc[3,b]+=g
                for h in range(4):
                    for b in range(nb): out[h,i,offset+b]=acc[h,b]/den[h] if den[h]>0 else fallback[offset+b]
                offset+=nb
    return out

def extract(tr, values, mask, fallback):
    _,lin,u=prepare(values,mask); lin=np.ascontiguousarray(lin,dtype=np.float32)
    _,_,ds,counts,bias=tr.parameters
    need(len(bias)==FEATURES and 84*sum(counts)==FEATURES,'Unexpected official feature layout')
    return weighted_features(lin,mask,u,ds,counts,bias,POS,fallback),lin

def parity(custom,official):
    delta=np.abs(custom-official);mae=float(delta.mean());maxerr=float(delta.max())
    # Small numerical differences near float32 bias ties are possible; disclose them.
    # Require exact agreement to rounding on >99.9% of feature entries; no silent drift.
    fraction=float(np.mean(delta>1e-6))
    need(mae<=1e-4 and fraction<=.001 and maxerr<=.05,
         f'Official PPV parity failed: MAE={mae:.7g}, max={maxerr:.7g}, fraction={fraction:.7g}')
    return mae,maxerr,fraction

def official_transform(tr,x):
    f=np.asarray(tr.transform(x[:,None,:]),dtype=np.float32)
    need(f.shape==(len(x),FEATURES) and np.isfinite(f).all(),'Invalid official features')
    return f

def factory(jobs):
    import aeon
    from aeon.transformations.collection.convolution_based import MiniRocket
    need(aeon.__version__=='1.4.0','Expected aeon==1.4.0 in existing .venv')
    need(np.array_equal(MiniRocket._indices,POS),'Kernel ordering mismatch')
    return MiniRocket(n_kernels=FEATURES,max_dilations_per_kernel=32,n_jobs=jobs,random_state=SEED)

def scalar_reference(x,m,u,ds,counts,bias,fb):
    """Slow independent direct dot-product check, use continuous random values."""
    out=np.empty((4,len(bias)));z=0;n=len(x)
    for a,d in enumerate(ds):
        for k,p in enumerate(POS):
            w=np.full(9,-1.);w[p]=2.;ts=range(n) if (a+k)%2==0 else range(4*d,n-4*d)
            conv=[];qq=[];gg=[]
            for t in ts:
                ix=t+(np.arange(9)-4)*d;real=(ix>=0)&(ix<n);idx=ix[real];ww=w[real];mm=m[idx];P=(ww>0).sum();N=(ww<0).sum();pp=((ww>0)&mm).sum();nn=((ww<0)&mm).sum()
                q=0.
                if mm.any():
                    if P==0 or N==0:q=mm.mean()
                    elif pp and nn:q=(pp*nn/(pp+nn))/(P*N/(P+N))
                conv.append(ww@x[idx]);qq.append(q);gg.append(1/(1+((ww*ww)@u[idx])/(18*d*d)))
            conv=np.array(conv);qq=np.array(qq);gg=np.array(gg)
            for b in range(counts[a]):
                h=conv>bias[z]
                for j,wt in enumerate((np.ones(len(h)),(qq>0).astype(float),qq,gg)):
                    out[j,z]=np.average(h,weights=wt) if wt.sum()>0 else fb[z]
                z+=1
    return out

def kernel_test():
    rng=np.random.default_rng(SEED); x=rng.normal(size=(4,37));m=rng.random(x.shape)>.5;m[:,0]=True;m[0]=False;m[0,12]=True
    _,lin,u=prepare(np.where(m,x,np.nan),m);lin=lin.astype(np.float32)
    ds=np.array([1,4],np.int32);counts=np.array([2,1],np.int32);bias=rng.normal(size=252).astype(np.float32);fb=np.full(252,.42,np.float32)
    f=weighted_features(lin,m,u,ds,counts,bias,POS,fb)
    for i in range(4):need(np.allclose(f[:,i],scalar_reference(lin[i],m[i],u[i],ds,counts,bias,fb),atol=1e-6),'Independent scalar mismatch')
    c=weighted_features(x.astype(np.float32),np.ones_like(m),np.zeros_like(x),ds,counts,bias,POS,fb)
    need(np.array_equal(c,np.broadcast_to(c[0],c.shape)),'Clean weighting must be identity')
    need(np.isfinite(f).all() and ((f>=0)&(f<=1)).all(),'Feature bounds failed')
    print('Kernel test passed: independent scalar, padding, clean identity, sparse input and bounds.',flush=True)

def self_test(jobs):
    kernel_test();rng=np.random.default_rng(SEED)
    for n in (15,40,128):
        x=rng.normal(size=(12,n)).astype(np.float32);tr=factory(jobs);tr.fit(x[:,None,:]);clean=official_transform(tr,x);fb=clean.mean(axis=0)
        f,_=extract(tr,x.astype(float),np.ones_like(x,dtype=bool),fb);parity(f[0],clean)
        need(np.array_equal(f,np.broadcast_to(f[0],f.shape)),'Clean weights mismatch')
        m=rng.random(x.shape)>.5;m[:,0]=True;f,lin=extract(tr,np.where(m,x,np.nan).astype(float),m,fb);parity(f[0],official_transform(tr,lin))
        sc=StandardScaler(with_mean=False).fit(clean);clf=RidgeClassifier(alpha=ALPHA,solver='lsqr').fit(sc.transform(clean),np.repeat(['a','b'],6));need(len(clf.predict(sc.transform(f[2])))==12,'Classifier failed')
    print('Official aeon self-test passed: short, medium and long series; clean and incomplete feature parity.',flush=True)

def dataset_run(name,signals,labels,foldmap,fold,hashes,jobs):
    X=np.asarray(signals,dtype=np.float64);y=np.asarray(labels);ids=np.arange(len(y));val=np.array([foldmap[int(i)][1]==fold for i in ids]);train=~val
    need(val.any() and train.any() and set(y[val])==set(y[train]),'Invalid fold classes')
    tr=factory(jobs);tr.fit(X[train,None,:].astype(np.float32));ft=official_transform(tr,X[train].astype(np.float32));fb=ft.mean(axis=0)
    sc=StandardScaler(with_mean=False).fit(ft);clf=RidgeClassifier(alpha=ALPHA,solver='lsqr').fit(sc.transform(ft),y[train])
    xv=X[val];yv=y[val];idx=ids[val];clean=official_transform(tr,xv.astype(np.float32));pred=clf.predict(sc.transform(clean));base=score(yv,pred)
    # Audit clean parity on all validation rows, not only a toy example.
    fc,_=extract(tr,xv,np.ones_like(xv,dtype=bool),fb);p=parity(fc[0],clean);need(np.array_equal(fc,np.broadcast_to(fc[0],fc.shape)),'Clean identity failed')
    common=dict(dataset=name,fold=fold,n_validation=int(val.sum()),n_features=FEATURES)
    def row(method,mech,pct,mh,features,pm,seconds):
        pp=clf.predict(sc.transform(features));s=score(yv,pp)
        return dict(**common,mechanism=mech,requested_pct=pct,method=method,mask_sha256=mh,**s,macro_f1_drop=base['macro_f1']-s['macro_f1'],feature_mae=float(np.abs(features-clean).mean()),prediction_agreement=float(np.mean(pp==pred)),parity_mae=pm[0],parity_max=pm[1],parity_fraction=pm[2],shared_weighted_seconds=seconds)
    rows=[row(k,'clean',0,'',clean,p,0.) for k in METHODS]
    for mech in MECHANISMS:
        masks=[dict(observed_masks(signals[int(i)],name,'TRAIN',int(i),0,mech,RATES)) for i in idx]
        for pct in RATES:
            h=hashlib.sha256();m=np.empty(xv.shape,dtype=bool)
            for j,i in enumerate(idx):
                bits=masks[j][pct];n=X.shape[1];need(bits.bit_count()==n-missing_count(n,pct),'Mask count mismatch')
                h.update(json.dumps([name,int(i),0,mech,pct,hex(bits)],separators=(',',':')).encode()+b'\n');m[j]=[(bits>>k)&1 for k in range(n)]
            mh=h.hexdigest();need(mh==hashes[fold,mech,pct],'Stage 09 mask mismatch')
            t=time.perf_counter();ff,lin=extract(tr,np.where(m,xv,np.nan),m,fb);seconds=time.perf_counter()-t
            official=official_transform(tr,lin);pm=parity(ff[0],official)
            for k,method in enumerate(METHODS):rows.append(row(method,mech,pct,mh,official if k==0 else ff[k],pm,seconds))
    return rows

def run(root,jobs):
    import aeon
    zp,dev,folds,ps,ms=verify(root);base=root/'resultados';prev=base/'09_gap_pooling';s=load(prev/'gap_summary.json');pc=load(prev/'gap_config.json')
    need(s['gap_verified'] and not s['issues'] and s['test_series_read']==s['confirmatory_series_read']==0,'Stage 09 incomplete')
    for f,h in s['output_sha256'].items():need(sha(prev/f)==h,'Stage 09 output changed: '+f)
    need(sha(root/'codigo9.py')==pc['script_sha256'] and pc['archive_sha256']==ps['archive_sha256'] and pc['protocol_sha256']==ms['protocol_summary_sha256'],'Stage 09 lineage mismatch')
    pilot=base/'06_minirocket_piloto';p=load(pilot/'pilot_summary.json');pconf=load(pilot/'pilot_config.json')
    for f,h in p['output_sha256'].items():need(sha(pilot/f)==h,'Stage 06 output changed')
    for f,key in [('codigo3.py','reader_sha256'),('codigo6.py','script_sha256')]:need(sha(root/f)==pconf[key],'Stage 06 script changed')
    hashes=defaultdict(dict)
    for r in read_csv(prev/'gap_by_fold.csv'):
        if r['method']=='linear_all' and int(r['requested_pct']):hashes[r['dataset']][int(r['fold']),r['mechanism'],int(r['requested_pct'])]=r['mask_sha256']
    need(set(hashes)=={r['dataset'] for r in dev} and all(len(v)==60 for v in hashes.values()),'Stage 09 hashes incomplete')
    old={(r['dataset'],r['mechanism'],int(r['requested_pct'])):r for r in read_csv(pilot/'pilot_by_dataset.csv') if r['imputer'] in ('none','linear')}
    out=base/'10_official_pooling';out.mkdir(parents=True,exist_ok=True);ck=out/'checkpoints';ck.mkdir(exist_ok=True)
    cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),imports_sha256={f:sha(root/f) for f in ('codigo3.py','codigo5.py','codigo6.py','codigo8.py','codigo9.py')},archive_sha256=ps['archive_sha256'],stage09_sha256=sha(prev/'gap_summary.json'),stage06_sha256=sha(pilot/'pilot_summary.json'),protocol_sha256=ms['protocol_summary_sha256'],seed=SEED,rates=list(RATES),folds=list(FOLDS),replicate=0,methods=list(METHODS),features=FEATURES,alpha=ALPHA,python=platform.python_version(),aeon=aeon.__version__,numpy=np.__version__,numba=numba.__version__,sklearn=sklearn.__version__,jobs=jobs,padding='official parity; support normalized over in-domain taps only; when one sign structurally absent use observed fraction; gap outside domain=0',training='official clean TRAIN fold fit; common scaler and ridge',selection='development Macro-F1 mean over 12 conditions; simple support_valid preferred if within 0.005 of best, otherwise best of weighted candidates; no further tuning on confirmatory',purpose='transfer validation, not final performance or latency benchmark')
    cp=out/'official_config.json';marker=out/'official_summary.json'
    if cp.exists():need(load(cp)==cfg,'Changed configuration; do not mix runs')
    else:atomic_json(cp,cfg)
    if marker.exists():
        saved=load(marker);need(saved['official_verified'] and saved['config_sha256']==sha(cp),'Summary mismatch')
        for f,h in saved['output_sha256'].items():need(sha(out/f)==h,'Changed output '+f)
        print(json.dumps(saved,indent=2));return
    rows=[];read=0;max_delta=0.;max_clean_delta=0.
    with ZipFile(zp) as z:
        entries=defaultdict(list)
        for e in z.infolist():
            name=PurePosixPath(e.filename).name
            if name.lower().endswith('_train.ts') and '__MACOSX' not in PurePosixPath(e.filename).parts:entries[name[:-9]].append(e)
        for j,r in enumerate(sorted(dev,key=lambda a:a['dataset']),1):
            name=r['dataset'];n=int(r['n_train']);length=int(r['series_length']);data=None
            for fold in FOLDS:
                f=ck/f'{name}_fold{fold}.json'
                if f.exists():
                    saved=load(f);need(saved['config_sha256']==sha(cp),'Checkpoint mismatch');rr=saved['rows']
                else:
                    if data is None:
                        need(len(entries[name])==1 and set(folds[name])==set(range(n)),'Invalid TRAIN or folds');data=list(read_train(z,entries[name][0],length));need(len(data)==n and all(y==folds[name][i][0] for i,(_,y) in enumerate(data)),'TRAIN labels mismatch');read+=n
                    rr=dataset_run(name,[x for x,_ in data],[y for _,y in data],folds[name],fold,hashes[name],jobs)
                    atomic_json(f,dict(config_sha256=sha(cp),rows=rr))
                expected={(m,p,k) for m in MECHANISMS for p in RATES for k in METHODS}|{('clean',0,k) for k in METHODS}
                need(len(rr)==len(expected) and {(a['mechanism'],a['requested_pct'],a['method']) for a in rr}==expected and all(a['dataset']==name and a['fold']==fold for a in rr),'Incomplete checkpoint')
                for a in rr:
                    if a['requested_pct']:need(a['mask_sha256']==hashes[name][fold,a['mechanism'],a['requested_pct']],'Checkpoint mask mismatch')
                    if fold==0 and a['method']=='official_linear':
                        o=old[name,a['mechanism'],a['requested_pct']];need(a['mask_sha256']==o['mask_sha256'],'Stage 06 mask mismatch');delta=abs(a['macro_f1']-float(o['macro_f1']));max_delta=max(max_delta,delta)
                        if a['requested_pct']==0:max_clean_delta=max(max_clean_delta,delta)
                rows.extend(rr);print(f'[{j}/24] {name} fold {fold} complete; clean F1={rr[0]["macro_f1"]:.4f}',flush=True)
    metrics=('accuracy','balanced_accuracy','macro_f1','macro_f1_drop','feature_mae','prediction_agreement');groups=defaultdict(list)
    for a in rows:groups[a['dataset'],a['mechanism'],a['requested_pct'],a['method']].append(a)
    by=[]
    for (d,m,p,k),rr in sorted(groups.items()):
        need(len(rr)==5,'Incomplete folds');by.append(dict(dataset=d,mechanism=m,requested_pct=p,method=k,n_folds=5,**{a:statistics.fmean(r[a] for r in rr) for a in metrics}))
    groups=defaultdict(list)
    for a in by:groups[a['mechanism'],a['requested_pct'],a['method']].append(a)
    glob=[]
    for (m,p,k),rr in sorted(groups.items()):
        need(len(rr)==24,'Incomplete datasets');glob.append(dict(mechanism=m,requested_pct=p,method=k,n_datasets=24,**{a:statistics.fmean(r[a] for r in rr) for a in metrics}))
    need(len(rows)==6240 and sum(a['n_validation'] for a in rows if a['mechanism']=='clean' and a['method']=='official_linear')==ps['development_train'],'Unexpected result count')
    ranking=[]
    for k in METHODS:
        rr=[a for a in glob if a['method']==k and a['requested_pct']>0];ranking.append(dict(method=k,mean_macro_f1=statistics.fmean(a['macro_f1'] for a in rr),mean_balanced_accuracy=statistics.fmean(a['balanced_accuracy'] for a in rr)))
    ranking.sort(key=lambda a:-a['mean_macro_f1']);scores={a['method']:a['mean_macro_f1'] for a in ranking};best=max(METHODS[1:],key=lambda k:scores[k]);candidate='support_valid' if scores[best]-scores['support_valid']<=.005 else best
    write_csv(out/'official_by_fold.csv',rows);write_csv(out/'official_by_dataset.csv',by);write_csv(out/'official_global.csv',glob)
    result=dict(script_version=VERSION,config_sha256=sha(cp),official_verified=True,issues=[],development_datasets=24,folds=5,development_train_read_this_run=read,validation_series_across_folds=ps['development_train'],test_series_read=0,confirmatory_series_read=0,rows=len(rows),fold0_max_macro_f1_delta_vs_stage06=max_delta,fold0_clean_max_delta_vs_stage06=max_clean_delta,fold0_parity_warning=max_delta>1e-6,max_feature_parity_mae=max(a['parity_mae'] for a in rows),max_feature_parity_error=max(a['parity_max'] for a in rows),max_feature_parity_fraction=max(a['parity_fraction'] for a in rows),ranking=ranking,preliminary_candidate=candidate,candidate_gain_vs_official=scores[candidate]-scores['official_linear'],clean_global=[a for a in glob if a['requested_pct']==0],global_at_50pct=[a for a in glob if a['requested_pct']==50],output_sha256={f:sha(out/f) for f in ('official_config.json','official_by_fold.csv','official_by_dataset.csv','official_global.csv')})
    atomic_json(marker,result);print(json.dumps(result,indent=2));print('Outputs:',out.resolve())

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--self-test',action='store_true');ap.add_argument('--kernel-test',action='store_true');a=ap.parse_args()
    try:
        need(1<=a.jobs<=numba.config.NUMBA_NUM_THREADS,'Invalid jobs');numba.set_num_threads(a.jobs)
        with threadpool_limits(limits=a.jobs):
            if a.kernel_test:kernel_test();return
            self_test(a.jobs)
            if not a.self_test:run(a.root,a.jobs)
    except (ValueError,KeyError,OSError,ArithmeticError,ImportError) as e:ap.exit(1,f'ERROR: {e}\nStage 10 incomplete; previous results unchanged.\n')
if __name__=='__main__':main()
