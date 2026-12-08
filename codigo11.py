"""Stage 11: reconcile stage 06/10 fold-0 warning and freeze candidate.
Development TRAIN only. No new classifiers or tuning. No TEST access.
Run with the existing Python 3.12 aeon 1.4.0 environment.
"""
import argparse, hashlib, json, statistics, platform
from pathlib import Path, PurePosixPath
from collections import defaultdict
from zipfile import ZipFile
from contextlib import nullcontext
import numpy as np
import numba, sklearn
from threadpoolctl import threadpool_limits, threadpool_info
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from codigo3 import read_train
from codigo5 import need, sha, load, read_csv, write_csv, observed_masks, missing_count, MECHANISMS
from codigo6 import verify, atomic_json, score, impute
from codigo9 import prepare
from codigo10 import factory, official_transform, self_test as official_self_test

VERSION='1.0'; RATES=(20,50,80); TOL=1e-9
METHODS=('official_linear','support_valid','support_weighted','gap_weighted')
METRICS=('accuracy','balanced_accuracy','macro_f1','feature_mae','prediction_agreement')

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def select(rows):
    expected={(m,p,k) for m in MECHANISMS for p in RATES for k in METHODS}|{('clean',0,k) for k in METHODS}
    keys=[(r['mechanism'],int(r['requested_pct']),r['method']) for r in rows]
    need(len(keys)==len(expected) and set(keys)==expected,'Unexpected global rows')
    need(all(int(r['n_datasets'])==24 for r in rows),'Wrong dataset count')
    scores={k:statistics.fmean(float(r['macro_f1']) for r in rows if r['method']==k and int(r['requested_pct'])>0) for k in METHODS}
    best=max(METHODS[1:],key=lambda k:scores[k]); candidate='support_valid' if scores[best]-scores['support_valid']<=.005 else best
    need(scores[candidate]>scores['official_linear'],'Candidate does not improve on baseline')
    return candidate,scores

def index_rows(rows,stage):
    out={}
    for r in rows:
        if stage==6 and r['imputer'] not in ('linear','none'):continue
        if stage==10 and (int(r['fold'])!=0 or r['method']!='official_linear'):continue
        key=(r['dataset'],r['mechanism'],int(r['requested_pct']))
        need(key not in out,'Duplicate result row');out[key]=r
    return out

def compare(old,new,names):
    expected={(d,m,p) for d in names for m in MECHANISMS for p in RATES}|{(d,'clean',0) for d in names}
    need(set(old)==set(new)==expected,'Incomplete stage 06/10 comparison')
    out=[]
    for key in sorted(expected):
        a,b=old[key],new[key];need(a['mask_sha256']==b['mask_sha256'],'Mask mismatch '+str(key));need(int(a['n_validation'])==int(b['n_validation']),'Validation size mismatch')
        delta={m:float(b[m])-float(a[m]) for m in METRICS}
        out.append(dict(dataset=key[0],mechanism=key[1],requested_pct=key[2],mask_sha256=a['mask_sha256'],**{'delta_'+k:v for k,v in delta.items()},different=any(abs(v)>TOL for v in delta.values())))
    return out

def make_input(signals,name,idx,mech,pct):
    x=np.asarray([signals[i] for i in idx],dtype=np.float64)
    if pct==0:return x.astype(np.float32),''
    mask=np.empty(x.shape,bool);h=hashlib.sha256()
    for j,i in enumerate(idx):
        bits=dict(observed_masks(signals[i],name,'TRAIN',i,0,mech,RATES))[pct]
        need(bits.bit_count()==x.shape[1]-missing_count(x.shape[1],pct),'Wrong count')
        h.update(json.dumps([name,i,0,mech,pct,hex(bits)],separators=(',',':')).encode()+b'\n')
        mask[j]=[(bits>>k)&1 for k in range(x.shape[1])]
    v=np.where(mask,x,np.nan)
    a=np.stack([impute(row,m,'linear') for row,m in zip(v,mask)])
    _,b,_=prepare(v,mask);b=b.astype(np.float32)
    need(np.array_equal(a,b),'Stage 06/10 imputation mismatch')
    return a,h.hexdigest()

def replay(signals,labels,name,foldmap,conditions,old,new,jobs):
    x=np.asarray(signals,np.float32);y=np.asarray(labels);val=np.array([foldmap[i][1]==0 for i in range(len(y))]);idx=np.flatnonzero(val).tolist();yv=y[val]
    need(val.any() and (~val).any() and set(yv)==set(y[~val]),'Invalid fold')
    modes={}
    for mode in ('stage06_unrestricted','stage10_limited'):
        with (nullcontext() if mode=='stage06_unrestricted' else threadpool_limits(limits=jobs)):
            tr=factory(jobs);tr.fit(x[~val,None,:]);f=official_transform(tr,x[~val]);sc=StandardScaler(with_mean=False).fit(f);clf=RidgeClassifier(alpha=1.,solver='lsqr').fit(sc.transform(f),y[~val]);clean=official_transform(tr,x[val]);pred0=clf.predict(sc.transform(clean));out={}
            for mech,pct in conditions:
                v,h=make_input(signals,name,idx,mech,pct);key=(name,mech,pct);need(h==old[key]['mask_sha256']==new[key]['mask_sha256'],'Replay mask mismatch')
                feat=official_transform(tr,v);pred=clf.predict(sc.transform(feat));s=score(yv,pred);s.update(feature_mae=float(np.abs(feat-clean).mean()),prediction_agreement=float(np.mean(pred==pred0)))
                out[(mech,pct)]=dict(metrics=s,train_features_sha256=digest(f),features_sha256=digest(feat),coef_sha256=digest(clf.coef_),prediction_sha256=hashlib.sha256(json.dumps(pred.tolist(),ensure_ascii=False).encode()).hexdigest())
            modes[mode]=out
    rows=[]
    for mech,pct in conditions:
        key=name,mech,pct;a=modes['stage06_unrestricted'][mech,pct];b=modes['stage10_limited'][mech,pct]
        err6=max(abs(a['metrics'][k]-float(old[key][k])) for k in METRICS);err10=max(abs(b['metrics'][k]-float(new[key][k])) for k in METRICS)
        rows.append(dict(dataset=name,mechanism=mech,requested_pct=pct,stage06_saved_f1=float(old[key]['macro_f1']),stage06_replay_f1=a['metrics']['macro_f1'],stage10_saved_f1=float(new[key]['macro_f1']),stage10_replay_f1=b['metrics']['macro_f1'],stage06_max_metric_delta=err6,stage10_max_metric_delta=err10,identical_train_features=a['train_features_sha256']==b['train_features_sha256'],identical_validation_features=a['features_sha256']==b['features_sha256'],identical_coefficients=a['coef_sha256']==b['coef_sha256'],identical_predictions=a['prediction_sha256']==b['prediction_sha256']))
    return rows

def self_test():
    rows=[dict(mechanism=m,requested_pct=p,method=k,n_datasets=24,macro_f1=(.61 if k=='gap_weighted' else .60 if k=='support_valid' else .59 if k=='support_weighted' else .54)) for m,p in [('clean',0)]+[(m,p) for m in MECHANISMS for p in RATES] for k in METHODS]
    need(select(rows)[0]=='gap_weighted','Selection failure')
    for r in rows:
        if r['method']=='support_valid':r['macro_f1']=.607
    need(select(rows)[0]=='support_valid','Simplicity margin failure')
    signals=[[float(i*i) for i in range(37)]]
    for m in MECHANISMS:
        for p in RATES:need(np.isfinite(make_input(signals,'synthetic',[0],m,p)[0]).all(),'Input test failed')
    print('Stage 11 local tests passed: selection, simplicity margin, observed-only interpolation and masks.',flush=True)

def run(root,jobs):
    import aeon
    zp,dev,folds,ps,ms=verify(root);base=root/'resultados';p6=base/'06_minirocket_piloto';p10=base/'10_official_pooling';s6=load(p6/'pilot_summary.json');s10=load(p10/'official_summary.json');c6=load(p6/'pilot_config.json');c10=load(p10/'official_config.json')
    for path,s,c,flag in [(p6,s6,'pilot_config.json','pilot_verified'),(p10,s10,'official_config.json','official_verified')]:
        need(s[flag] and not s['issues'] and s['test_series_read']==s['confirmatory_series_read']==0,'Unverified stage')
        need(sha(path/c)==s['config_sha256'],'Config mismatch')
        for f,h in s['output_sha256'].items():need(sha(path/f)==h,'Changed output '+f)
    need(sha(root/'codigo6.py')==c6['script_sha256'] and sha(root/'codigo10.py')==c10['script_sha256'],'Source code changed')
    for f,h in c10['imports_sha256'].items():need(sha(root/f)==h,'Imported source changed '+f)
    need(c10['stage06_sha256']==sha(p6/'pilot_summary.json') and c10['archive_sha256']==ps['archive_sha256'],'Lineage mismatch')
    need(c6['n_features']==c10['features']==1008 and c6['alpha']==c10['alpha']==1. and c6['seed']==c10['seed']==2026,'Model settings mismatch')
    need(c6['environment']['jobs']==c10['jobs']==jobs,'Use same --jobs as stages 06 and 10')
    for k,v in [('aeon',aeon.__version__),('numpy',np.__version__),('numba',numba.__version__),('sklearn',sklearn.__version__)]:need(c10[k]==v and c6['environment'][k]==v,'Environment changed: '+k)
    names={r['dataset'] for r in dev};old=index_rows(read_csv(p6/'pilot_by_dataset.csv'),6);new=index_rows(read_csv(p10/'official_by_fold.csv'),10);comparison=compare(old,new,names)
    candidate,scores=select(read_csv(p10/'official_global.csv'));need(candidate==s10['preliminary_candidate']=='gap_weighted','Candidate mismatch')
    maxdelta=max(abs(r['delta_macro_f1']) for r in comparison);need(abs(maxdelta-s10['fold0_max_macro_f1_delta_vs_stage06'])<=TOL,'Reported warning mismatch')
    need(s10['max_feature_parity_error']<=.05 and s10['max_feature_parity_mae']<=1e-4 and s10['max_feature_parity_fraction']<=.001,'Stage 10 feature parity failed')
    out=base/'11_reproducibilidad';out.mkdir(exist_ok=True);cfg=dict(version=VERSION,script_sha256=sha(Path(__file__)),stage06_sha256=sha(p6/'pilot_summary.json'),stage10_sha256=sha(p10/'official_summary.json'),protocol_sha256=ms['protocol_summary_sha256'],jobs=jobs,tolerance=TOL,python=platform.python_version(),threadpools=threadpool_info())
    # Threadpool inventory is diagnostic only; no old results are overwritten.
    cfgpath=out/'audit_config.json';marker=out/'reproducibility_summary.json'
    if marker.exists():
        saved=load(marker);need(saved['config_sha256']==sha(cfgpath),'Existing audit config changed')
        for f,h in saved['output_sha256'].items():need(sha(out/f)==h,'Existing output changed '+f)
        if saved['reproducibility_verified']:print(json.dumps(saved,indent=2));return
    atomic_json(cfgpath,cfg);write_csv(out/'fold0_comparison.csv',comparison)
    affected=defaultdict(set)
    for r in comparison:
        if r['different']:affected[r['dataset']].add((r['mechanism'],r['requested_pct']))
    # Replay all twelve conditions and clean on affected datasets, to detect new drift.
    replayed=[];read=0
    with ZipFile(zp) as z:
        entries=defaultdict(list)
        for e in z.infolist():
            n=PurePosixPath(e.filename).name
            if n.lower().endswith('_train.ts') and '__MACOSX' not in PurePosixPath(e.filename).parts:entries[n[:-9]].append(e)
        for r in sorted(dev,key=lambda r:r['dataset']):
            name=r['dataset']
            if name not in affected:continue
            need(len(entries[name])==1,'Missing train member');data=list(read_train(z,entries[name][0],int(r['series_length'])));need(len(data)==int(r['n_train']) and all(y==folds[name][i][0] for i,(_,y) in enumerate(data)),'TRAIN mismatch');read+=len(data)
            cond=[('clean',0)]+[(m,p) for m in MECHANISMS for p in RATES]
            replayed.extend(replay([x for x,y in data],[y for x,y in data],name,folds[name],cond,old,new,jobs));print('Replayed',name,flush=True)
    # Verify replay of stage 10; historical stage 06 must also match for full reconciliation.
    bad6=[r for r in replayed if r['stage06_max_metric_delta']>TOL];bad10=[r for r in replayed if r['stage10_max_metric_delta']>TOL]
    issues=[]
    if bad6:issues.append('Stage 06 historical scores not fully reproduced under current unrestricted thread setting.')
    if bad10:issues.append('Stage 10 scores not fully reproduced under fixed thread setting.')
    if replayed:write_csv(out/'replay_diagnostics.csv',replayed)
    explanation=sum(r['identical_train_features'] and r['identical_validation_features'] and not r['identical_predictions'] for r in replayed)
    files=['audit_config.json','fold0_comparison.csv']+(['replay_diagnostics.csv'] if replayed else [])
    if not issues:
        freeze=dict(status='candidate_frozen_for_primary_controlled_comparison',candidate=candidate,baseline='official_linear',ablations=['support_valid','support_weighted'],transform='aeon 1.4.0 MiniRocket; official padding and thresholds; codigo10.gap_weighted unchanged',features=1008,seed=2026,alpha=1.,solver='lsqr',scaler='StandardScaler(with_mean=False)',threads=jobs,training='clean official TRAIN only',evaluation='88 frozen confirmatory datasets; official TEST; no tuning',primary='equal-weight dataset mean Macro-F1 difference; average over 4 mechanisms x 3 rates x 5 mask replicates',rates_pct=list(RATES),mechanisms=list(MECHANISMS),replicates=list(range(5)),secondary=['balanced accuracy','accuracy','clean equivalence','per-mechanism results','family-aware sensitivity','time and peak memory measured separately'],statistics='paired dataset and family-aware sensitivity; predefine inference and comparator protocol before TEST',development_scores=scores,stage10_config_sha256=s10['config_sha256'],stage10_script_sha256=c10['script_sha256'],protocol_sha256=ms['protocol_summary_sha256'],note='External benchmark and efficiency implementation/protocol still require specification before accessing TEST. No superiority claim outside development.')
        atomic_json(out/'candidate_freeze.json',freeze);files.append('candidate_freeze.json')
    result=dict(script_version=VERSION,config_sha256=sha(cfgpath),reproducibility_verified=not issues,issues=issues,fold0_comparisons=len(comparison),affected_datasets=sorted(affected),differing_rows=sum(r['different'] for r in comparison),max_original_macro_f1_delta=maxdelta,replay_rows=len(replayed),stage06_replay_mismatches=len(bad6),stage10_replay_mismatches=len(bad10),same_features_different_predictions_rows=explanation,development_train_read=read,confirmatory_series_read=0,test_series_read=0,candidate=candidate,candidate_frozen=not issues,output_sha256={f:sha(out/f) for f in files})
    atomic_json(marker,result);print(json.dumps(result,indent=2));print('Outputs:',out.resolve())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--jobs',type=int,default=2);p.add_argument('--self-test',action='store_true');a=p.parse_args();need(1<=a.jobs<=numba.config.NUMBA_NUM_THREADS,'Invalid jobs');numba.set_num_threads(a.jobs);self_test()
    if a.self_test:
        with threadpool_limits(limits=a.jobs):official_self_test(a.jobs)
    else:run(a.root,a.jobs)
if __name__=='__main__':main()
