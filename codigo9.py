"""Stage 09: gap-aware PPV development replication, all five frozen TRAIN folds.
No TEST or confirmatory signals. Run --self-test before full experiment.
"""
import argparse, hashlib, json, platform, statistics, time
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
import codigo8 as previous

VERSION='1.0'; SEED=2026; REP=0; RATES=(20,50,80); ALPHA=1.
METHODS=previous.METHODS+('gap_weighted','gap_support_weighted')
FOLDS=tuple(range(5))

def prepare(v,m):
    """Observed-only interpolation and a gap-geometry uncertainty proxy.
    Interior: product of distances to observed brackets; edge: squared distance.
    No missing original values are used. Units: samples squared.
    """
    need(v.ndim==2 and v.shape==m.shape and m.any(axis=1).all(),'Invalid mask')
    need(np.isfinite(v[m]).all() and np.isnan(v[~m]).all(),'Expected observed-only values')
    n=v.shape[1]; t=np.arange(n); lin=np.empty_like(v); u=np.empty_like(v)
    for i in range(len(v)):
        ix=np.flatnonzero(m[i]); lin[i]=np.interp(t,ix,v[i,ix]); j=np.searchsorted(ix,t)
        left=ix[np.maximum(j-1,0)]; right=ix[np.minimum(j,len(ix)-1)]
        u[i]=np.where(t<ix[0],(ix[0]-t)**2,np.where(t>ix[-1],(t-ix[-1])**2,(t-left)*(right-t)))
        u[i,m[i]]=0.
    return np.where(m,v,0.),lin,u

@njit(parallel=True)
def transform(x,m,lin,u,ds,bias,pos,fallback):
    ns,n=x.shape; nf=bias.size; out=np.empty((7,ns,nf),np.float32)
    for i in prange(ns):
        for a in range(len(ds)):
            d=ds[a]; L=n-8*d; acc=np.zeros((7,84,4)); den=np.zeros((7,84))
            for t in range(L):
                sx=0.;sl=0.;su=0.;obs=0
                for j in range(9):
                    ix=t+j*d;sx+=x[i,ix];sl+=lin[i,ix];su+=u[i,ix];obs+=int(m[i,ix])
                for k in range(84):
                    j0=t+pos[k,0]*d;j1=t+pos[k,1]*d;j2=t+pos[k,2]*d
                    zl=3.*(lin[i,j0]+lin[i,j1]+lin[i,j2])-sl
                    p=int(m[i,j0])+int(m[i,j1])+int(m[i,j2]);neg=obs-p
                    valid=p>0 and neg>0; q=0.;zb=0.
                    if valid:
                        sp=x[i,j0]+x[i,j1]+x[i,j2]
                        zb=zl if obs==9 else 6.*(sp/p-(sx-sp)/neg)
                        q=.5*p*neg/(p+neg)
                    # Squared kernel weights: 4 on positives, 1 on negatives.
                    g=1./(1.+(su+3.*(u[i,j0]+u[i,j1]+u[i,j2]))/(18.*d*d))
                    den[0,k]+=1.;den[5,k]+=g
                    if valid:
                        den[1,k]+=1.;den[2,k]+=q;den[3,k]+=1.;den[4,k]+=q;den[6,k]+=g*q
                    for b in range(4):
                        if zl>bias[a,k,b]:
                            acc[0,k,b]+=1.;acc[5,k,b]+=g
                            if valid:
                                acc[1,k,b]+=1.;acc[2,k,b]+=q;acc[6,k,b]+=g*q
                        if valid and zb>bias[a,k,b]:
                            acc[3,k,b]+=1.;acc[4,k,b]+=q
            for k in range(84):
                for b in range(4):
                    j=(a*84+k)*4+b
                    for h in range(7):out[h,i,j]=acc[h,k,b]/den[h,k] if den[h,k]>0 else fallback[j]
    return out

def extract(v,m,ds,bias,fallback):
    v=np.asarray(v,dtype=np.float64);m=np.asarray(m,dtype=bool)
    x,lin,u=prepare(v,m)
    f=transform(x,m,lin,u,ds,bias,previous.POS,fallback)
    need(np.isfinite(f).all() and ((f>=0)&(f<=1)).all(),'Invalid feature output')
    return f

def reference_gap(v,m,ds,bias,fb):
    _,lin,u=prepare(v[None,:],m[None,:]);lin=lin[0];u=u[0];out=[]
    for a,d in enumerate(ds):
        idx=np.arange(len(v)-8*d)[:,None]+d*np.arange(9)
        for k,p in enumerate(previous.POS):
            w=np.full(9,-1.);w[p]=2.;n=np.setdiff1d(np.arange(9),p)
            z=lin[idx]@w; g=1/(1+(u[idx]@(w*w))/(18*d*d))
            np_=m[idx][:,p].sum(axis=1);nn=m[idx][:,n].sum(axis=1);q=.5*np_*nn/np.maximum(np_+nn,1)
            for b in range(4):
                hit=z>bias[a,k,b];j=(a*84+k)*4+b
                out.append([np.average(hit,weights=g),np.average(hit,weights=g*q) if (g*q).sum()>0 else fb[j]])
    return np.array(out).T

def self_test():
    rng=np.random.default_rng(SEED);x=rng.normal(size=(8,37));ds=previous.dilations(37);b=previous.fit_bias(x,ds)
    fc=previous.clean_features(x,ds,b);fb=fc.mean(axis=0);m=rng.random(x.shape)>.5;m[:,0]=True;m[0]=False;m[0,4]=True
    v=np.where(m,x,np.nan);f=extract(v,m,ds,b,fb);old,_=previous.extract(v,m,ds,b,fb)
    need(np.allclose(f[:5],old,atol=1e-7,rtol=0),'Stage 08 feature mismatch')
    for i in range(3):need(np.allclose(f[5:,i],reference_gap(v[i],m[i],ds,b,fb),atol=1e-7,rtol=0),'Gap reference mismatch')
    need(np.allclose(extract(x,np.ones_like(m),ds,b,fb),fc,atol=1e-7,rtol=0),'Clean equivalence failed')
    need(np.allclose(extract(np.where(m,x+13,np.nan),m,ds,b,fb),f,atol=1e-7,rtol=0),'Shift invariance failed')
    _,_,u=prepare(np.array([[np.nan,1.,np.nan,np.nan,4.,np.nan]]),np.array([[0,1,0,0,1,0]],bool))
    need(np.array_equal(u,[[1,0,2,2,0,1]]),'Gap geometry failed')
    need(np.allclose(f[6,0],fb),'No support fallback failed')
    print('Self-test passed: stage 08 parity, independent gap reference, clean equivalence, shift invariance, gap geometry, fallback.',flush=True)

def dataset_run(name,signals,labels,foldmap,fold,pilot_hashes):
    X=np.asarray(signals,dtype=np.float64);y=np.asarray(labels);ids=np.arange(len(y));val=np.array([foldmap[int(i)][1]==fold for i in ids]);tr=~val
    need(tr.any() and val.any() and set(y[tr])==set(y[val]),'Invalid fold classes')
    ds=previous.dilations(X.shape[1]);b=previous.fit_bias(X[tr],ds);fc=previous.clean_features(X[tr],ds,b);fb=fc.mean(axis=0)
    sc=StandardScaler(with_mean=False).fit(fc);clf=RidgeClassifier(alpha=ALPHA,solver='lsqr').fit(sc.transform(fc),y[tr])
    xv=X[val];yv=y[val];idx=ids[val];clean=previous.clean_features(xv,ds,b);pred=clf.predict(sc.transform(clean));base=score(yv,pred)
    common=dict(dataset=name,fold=fold,n_validation=int(val.sum()),n_features=b.size)
    rows=[dict(**common,mechanism='clean',requested_pct=0,method=k,mask_sha256='',**base,macro_f1_drop=0.,feature_mae=0.,prediction_agreement=1.) for k in METHODS]
    for mech in MECHANISMS:
        masks=[dict(observed_masks(signals[int(i)],name,'TRAIN',int(i),REP,mech,RATES)) for i in idx]
        for pct in RATES:
            h=hashlib.sha256();m=np.empty(xv.shape,dtype=bool)
            for j,i in enumerate(idx):
                bits=masks[j][pct];n=X.shape[1];need(bits.bit_count()==n-missing_count(n,pct),'Mask count mismatch')
                h.update(json.dumps([name,int(i),REP,mech,pct,hex(bits)],separators=(',',':')).encode()+b'\n');m[j]=[(bits>>k)&1 for k in range(n)]
            mh=h.hexdigest()
            if fold==0:need(mh==pilot_hashes[mech,pct],'Fold 0 mask differs from pilot')
            ff=extract(np.where(m,xv,np.nan),m,ds,b,fb)
            for k,method in enumerate(METHODS):
                pp=clf.predict(sc.transform(ff[k]));metrics=score(yv,pp)
                rows.append(dict(**common,mechanism=mech,requested_pct=pct,method=method,mask_sha256=mh,**metrics,macro_f1_drop=base['macro_f1']-metrics['macro_f1'],feature_mae=float(np.abs(ff[k]-clean).mean()),prediction_agreement=float(np.mean(pp==pred))))
    return rows

def run(root,jobs):
    zp,dev,folds,ps,ms=verify(root);base=root/'resultados';prev=base/'08_pooling';s=load(prev/'pooling_summary.json');pc=load(prev/'pooling_config.json')
    need(s['pooling_verified'] and not s['issues'] and s['test_series_read']==s['confirmatory_series_read']==0,'Stage 08 incomplete')
    for f,h in s['output_sha256'].items():need(sha(prev/f)==h,'Stage 08 output changed: '+f)
    need(sha(root/'codigo8.py')==pc['script_sha256'] and pc['archive_sha256']==ps['archive_sha256'] and pc['protocol_sha256']==ms['protocol_summary_sha256'],'Stage 08 lineage mismatch')
    pilot=base/'06_minirocket_piloto';p=load(pilot/'pilot_summary.json');pconf=load(pilot/'pilot_config.json')
    need(pc['pilot_summary_sha256']==sha(pilot/'pilot_summary.json') and sha(root/'codigo6.py')==pconf['script_sha256'] and sha(root/'codigo3.py')==pconf['reader_sha256'],'Reader/pilot lineage mismatch')
    for f,h in p['output_sha256'].items():need(sha(pilot/f)==h,'Pilot output changed')
    hashes=defaultdict(dict);old={}
    for r in read_csv(prev/'pooling_by_dataset.csv'):
        key=(r['dataset'],r['mechanism'],int(r['requested_pct']),r['method']);old[key]=r
        if r['method']=='linear_all' and key[2]:hashes[key[0]][key[1],key[2]]=r['mask_sha256']
    need(len(old)==1560 and len(hashes)==24,'Incomplete stage 08 rows')
    out=base/'09_gap_pooling';out.mkdir(parents=True,exist_ok=True);ck=out/'checkpoints';ck.mkdir(exist_ok=True)
    cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),previous_sha256=sha(prev/'pooling_summary.json'),archive_sha256=ps['archive_sha256'],protocol_sha256=ms['protocol_summary_sha256'],seed=SEED,folds=list(FOLDS),replicate=REP,rates=list(RATES),mechanisms=list(MECHANISMS),methods=list(METHODS),alpha=ALPHA,python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,sklearn=sklearn.__version__,jobs=jobs,training='clean fitting rows only; shared stage 08 thresholds, scaler and ridge',gap='interior bracket distance product; edge squared distance; observed zero; g=1/(1+sum(w^2*u)/(18*d^2))',candidates='fixed g and g*q; no search over lambda',purpose='exploratory 5-fold development; fold 0 previously examined; no confirmatory inference')
    cp=out/'gap_config.json';marker=out/'gap_summary.json'
    if cp.exists():need(load(cp)==cfg,'Changed configuration; preserve previous run separately')
    else:atomic_json(cp,cfg)
    if marker.exists():
        saved=load(marker);need(saved['gap_verified'] and saved['config_sha256']==sha(cp),'Summary mismatch')
        for f,h in saved['output_sha256'].items():need(sha(out/f)==h,'Changed output '+f)
        print(json.dumps(saved,indent=2));return
    rows=[];read=0;max_delta=0.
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
                    rr=dataset_run(name,[x for x,_ in data],[y for _,y in data],folds[name],fold,hashes[name])
                    atomic_json(f,dict(config_sha256=sha(cp),rows=rr))
                expected={(m,p,k) for m in MECHANISMS for p in RATES for k in METHODS}|{('clean',0,k) for k in METHODS}
                need(len(rr)==len(expected) and {(a['mechanism'],a['requested_pct'],a['method']) for a in rr}==expected and all(a['dataset']==name and a['fold']==fold for a in rr),'Incomplete checkpoint')
                if fold==0:
                    for a in rr:
                        if a['method'] in previous.METHODS:
                            o=old[name,a['mechanism'],a['requested_pct'],a['method']];need(a['mask_sha256']==o['mask_sha256'],'Prior mask mismatch')
                            max_delta=max(max_delta,abs(a['macro_f1']-float(o['macro_f1'])))
                rows.extend(rr);print(f'[{j}/24] {name} fold {fold} complete',flush=True)
    metrics=('accuracy','balanced_accuracy','macro_f1','macro_f1_drop','feature_mae','prediction_agreement')
    groups=defaultdict(list)
    for a in rows:groups[a['dataset'],a['mechanism'],a['requested_pct'],a['method']].append(a)
    by=[]
    for (d,m,p,k),rr in sorted(groups.items()):
        need(len(rr)==5,'Incomplete folds');by.append(dict(dataset=d,mechanism=m,requested_pct=p,method=k,n_folds=5,**{a:statistics.fmean(r[a] for r in rr) for a in metrics}))
    groups=defaultdict(list)
    for a in by:groups[a['mechanism'],a['requested_pct'],a['method']].append(a)
    glob=[]
    for (m,p,k),rr in sorted(groups.items()):
        need(len(rr)==24,'Incomplete datasets');glob.append(dict(mechanism=m,requested_pct=p,method=k,n_datasets=24,**{a:statistics.fmean(r[a] for r in rr) for a in metrics}))
    need(len(rows)==24*5*13*7 and sum(a['n_validation'] for a in rows if a['mechanism']=='clean' and a['method']=='linear_all')==ps['development_train'],'Unexpected result count')
    write_csv(out/'gap_by_fold.csv',rows);write_csv(out/'gap_by_dataset.csv',by);write_csv(out/'gap_global.csv',glob)
    ranking=[]
    for k in METHODS:
        rr=[a for a in glob if a['method']==k and a['requested_pct']>0];ranking.append(dict(method=k,mean_macro_f1=statistics.fmean(a['macro_f1'] for a in rr),mean_balanced_accuracy=statistics.fmean(a['balanced_accuracy'] for a in rr)))
    ranking.sort(key=lambda a:-a['mean_macro_f1'])
    # Fold 0 differences are disclosed rather than silently ignored; floating point/library differences can affect predictions.
    res=dict(script_version=VERSION,config_sha256=sha(cp),gap_verified=True,issues=[],development_datasets=24,folds=5,development_train_read_this_run=read,validation_series_across_folds=ps['development_train'],test_series_read=0,confirmatory_series_read=0,rows=len(rows),fold0_max_macro_f1_delta_vs_stage08=max_delta,fold0_parity_warning=max_delta>1e-6,ranking=ranking,global_at_50pct=[a for a in glob if a['requested_pct']==50],output_sha256={f:sha(out/f) for f in ('gap_config.json','gap_by_fold.csv','gap_by_dataset.csv','gap_global.csv')})
    atomic_json(marker,res);print(json.dumps(res,indent=2));print('Outputs:',out.resolve())

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    try:
        need(1<=a.jobs<=numba.config.NUMBA_NUM_THREADS,'Invalid jobs');numba.set_num_threads(a.jobs)
        with threadpool_limits(limits=a.jobs):
            self_test()
            if not a.self_test:run(a.root,a.jobs)
    except (ValueError,KeyError,OSError,ArithmeticError,ImportError) as e:ap.exit(1,f'ERROR: {e}\nStage 09 incomplete; previous results unchanged.\n')
if __name__=='__main__':main()
