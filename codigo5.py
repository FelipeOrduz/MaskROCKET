"""Stage 05: reproducible missingness generators and convolution support audit.
Standard library only. Reads development TRAIN only; never opens TEST members.
Mask convention: bit i=1 means sample i is observed. Import mask_order and
observed_masks in later experiments to reproduce the same mask realizations.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import tempfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from codigo3 import read_train

VERSION = '1.0'
SEED = 2026
RATES = (0,5,10,20,30,40,50,60,70,80)
MECHANISMS = ('random','block','intermittent','value_dependent')
AUDIT_CAP = 32
REPLICATES = 2

def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))

def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def write_csv(p,rows):
    need(bool(rows),f'Empty output: {p.name}')
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def rng_for(*keys):
    raw=json.dumps([SEED,'maskrocket-v1',*keys],ensure_ascii=False,separators=(',',':')).encode()
    return random.Random(int.from_bytes(hashlib.sha256(raw).digest(),'big'))

def missing_count(n,pct):
    need(n>=1 and isinstance(pct,int) and 0<=pct<=100,'Invalid length/rate')
    return min(n-1,(n*pct+50)//100) # retain at least one sample

def mask_order(x, dataset, partition, index, replicate, mechanism):
    """Permutation of sample indices; its first k entries are removed.
    The complete x is used only by the simulator, never given to a classifier.
    partition must be the stable original split ID (TRAIN or TEST), not CV role.
    """
    n=len(x); need(n>0,'Empty signal')
    need(mechanism in MECHANISMS,'Unknown missingness mechanism')
    rng=rng_for(dataset,partition,index,replicate,mechanism)
    order=list(range(n))
    if mechanism=='random': rng.shuffle(order)
    elif mechanism=='block':
        anchor=rng.randrange(n)
        # Every prefix is contiguous; random anchor, not uniform block start.
        order.sort(key=lambda i:(abs(i-anchor),i))
    elif mechanism=='intermittent':
        parts=[]
        for j in range(min(4,n)):
            lo=j*n//min(4,n); hi=(j+1)*n//min(4,n)
            anchor=rng.randrange(lo,hi)
            parts.append(sorted(range(lo,hi),key=lambda i:(abs(i-anchor),i)))
        rng.shuffle(parts)
        order=[a[k] for k in range(max(map(len,parts))) for a in parts if k<len(a)]
    else:
        # Weighted sampling without replacement, exponential race. Larger
        # absolute deviations from the mean have greater missingness propensity.
        mu=statistics.fmean(x); sd=math.sqrt(statistics.fmean((v-mu)**2 for v in x))
        keys=[(-math.log1p(-rng.random())/(0.1+(abs(v-mu)/sd if sd else 0.0)),i) for i,v in enumerate(x)]
        order=[i for _,i in sorted(keys)]
    return order

def observed_masks(x,dataset,partition,index,replicate,mechanism,rates=RATES):
    order=mask_order(x,dataset,partition,index,replicate,mechanism)
    n=len(x); mask=(1<<n)-1; done=0
    for p in sorted(set(rates)):
        target=missing_count(n,p)
        for i in order[done:target]: mask ^= 1<<i
        done=target
        need(mask.bit_count()==n-target,'Incorrect number of observed samples')
        yield p,mask

def diagnostic_dilations(n):
    """Powers of two and maximum feasible dilation, not MiniROCKET's exact schedule."""
    maximum=(n-1)//8; need(maximum>=1,'Signal shorter than kernel')
    result=[];d=1
    while d<=maximum: result.append(d);d*=2
    return sorted(set(result+[maximum]))

def count_hist(mask,n,d):
    """Histogram of observed tap count across unpadded length-9 windows.
    Bit-sliced integer addition gives the exact count at each window start.
    """
    L=n-8*d; need(L>0,'Invalid dilation'); bound=(1<<L)-1
    planes=[0]*4
    for j in range(9):
        carry=(mask>>(j*d))&bound
        for b in range(4):
            carry,planes[b]=carry&planes[b],carry^planes[b]
    hist=[]
    for k in range(10):
        hits=bound
        for b in range(4): hits &= planes[b] if k&(1<<b) else ~planes[b]
        hist.append(hits.bit_count())
    need(sum(hist)==L,'Window count mismatch')
    return hist

# Across all 84 possible kernels, for k observed taps, choosing a of these as
# positive and 3-a of the unobserved taps gives C(k,a)*C(9-k,3-a) kernels.
# Each tuple stores valid, raw-unbalanced, and effective-support sum.
def coeff(k):
    valid=unbalanced=0; qsum=0.0; total=0
    for a in range(4):
        b=k-a
        if not (0<=a<=k and 0<=3-a<=9-k and 0<=b<=6): continue
        mult=math.comb(k,a)*math.comb(9-k,3-a); total+=mult
        if 2*a-b!=0: unbalanced+=mult
        if a and b:
            valid+=mult; qsum+=mult*0.5/(1/a+1/b)
    need(total==84,'Invalid combinatorial kernel count')
    return valid,unbalanced,qsum
COEFF=[coeff(k) for k in range(10)]

def self_test():
    rng=random.Random(31)
    for n in (15,23,64,129):
        x=[math.sin(i/3) for i in range(n)]
        for mechanism in MECHANISMS:
            result=list(observed_masks(x,'synthetic','TRAIN',4,0,mechanism))
            need(result==list(observed_masks(x,'synthetic','TRAIN',4,0,mechanism)),'Nonreproducible masks')
            prev=(1<<n)-1
            for p,m in result:
                need(m&prev==m and m.bit_count()==n-missing_count(n,p),'Non-nested or incorrect mask')
                prev=m
                if mechanism=='block':
                    missing=[i for i in range(n) if not (m>>i)&1]
                    need(not missing or missing[-1]-missing[0]+1==len(missing),'Noncontiguous block')
        for d in diagnostic_dilations(n):
            m=rng.getrandbits(n); actual=count_hist(m,n,d); expected=[0]*10
            for i in range(n-8*d): expected[sum((m>>(i+j*d))&1 for j in range(9))]+=1
            need(actual==expected,'Bitwise histogram differs from brute force')
    for pattern in range(512):
        k=pattern.bit_count(); v=u=0;q=0.0
        for positive in combinations(range(9),3):
            a=sum((pattern>>j)&1 for j in positive);b=k-a
            v+=bool(a and b);u+=2*a-b!=0
            if a and b: q+=0.5/(1/a+1/b)
        cv,cu,cq=COEFF[k]
        need((v,u)==(cv,cu) and math.isclose(q,cq,abs_tol=1e-12),'Kernel enumeration mismatch')
    need(COEFF[9]==(84,0,84.0),'Complete support incorrect')
    print('Self-tests passed: masks, nesting, block, window histogram, all 512 tap patterns x 84 kernels.',flush=True)

def run(root):
    self_test()
    p=root/'resultados/04_protocolo'; b=root/'resultados/02_benchmark'; c=root/'resultados/03_caracterizacion'
    out=root/'resultados/05_mascaras'; out.mkdir(parents=True,exist_ok=True)
    summary=load(p/'protocol_summary.json'); verified=load(b/'benchmark_verification.json'); char=load(c/'characterization_summary.json')
    need(summary['protocol_verified'] and not summary['issues'] and summary['test_series_read']==0,'Stage 04 not verified')
    need(verified['benchmark_verified'] and char['characterization_verified'],'Previous stages not verified')
    zp=root/'Univariate2018_ts.zip'; ah=sha(zp)
    need(ah==summary['archive_sha256']==verified['archive_sha256']==char['archive_sha256'],'Archive hash mismatch')
    need(sha(b/'benchmark_112.csv')==summary['benchmark_csv_sha256']==verified['benchmark_csv_sha256'],'Benchmark hash mismatch')
    for f,h in summary['characterization_input_sha256'].items(): need(sha(c/f)==h,f'Characterization modified: {f}')
    for f,h in summary['output_sha256'].items(): need(sha(p/f)==h,f'Frozen protocol modified: {f}')
    marker=out/'mask_audit_summary.json'; ph=sha(p/'protocol_summary.json'); code_hash=sha(Path(__file__))
    if marker.exists():
        old=load(marker)
        need(old['mask_audit_verified'] and old['protocol_summary_sha256']==ph and old['script_sha256']==code_hash,'Existing stage differs; refusing overwrite')
        for f,h in old['output_sha256'].items(): need(sha(out/f)==h,f'Output modified: {f}')
        print(json.dumps(old,indent=2));print('Existing verified outputs:',out.resolve());return
    dev=read_csv(p/'development_24.csv'); conf=read_csv(p/'confirmatory_88.csv')
    names={r['dataset'] for r in dev}; cn={r['dataset'] for r in conf}
    need(len(dev)==len(names)==24 and len(conf)==len(cn)==88 and not names&cn and names==set(summary['development_datasets']),'Split mismatch')
    need(not ({r['family'] for r in dev}&{r['family'] for r in conf}),'Family overlap')
    folds=defaultdict(dict)
    for r in read_csv(p/'development_cv_folds.csv'):
        n=r['dataset'];i=int(r['train_index']);f=int(r['validation_fold'])
        need(n in names and i not in folds[n] and 0<=f<5,'Invalid fold row')
        folds[n][i]=(r['label'],f)
    records=[]; samples=[]; rates_rows=[]; read_count=0; n_masks=0; digest=hashlib.sha256()
    with ZipFile(zp) as z:
        entries=defaultdict(list)
        for e in z.infolist():
            base=PurePosixPath(e.filename).name
            if base.lower().endswith('_train.ts') and '__MACOSX' not in PurePosixPath(e.filename).parts: entries[base[:-9]].append(e)
        for j,r in enumerate(sorted(dev,key=lambda r:r['dataset']),1):
            name=r['dataset'];n=int(r['n_train']);length=int(r['series_length']);ds=diagnostic_dilations(length)
            need(len(entries[name])==1 and set(folds[name])==set(range(n)),f'{name}: missing TRAIN or fold indices')
            selected=set(rng_for('audit_sample',name).sample(range(n),min(n,AUDIT_CAP)))
            # Each entry: count of windows with k observed taps (pooled across sampled series/replicates).
            agg=defaultdict(lambda:[0]*10); counts=defaultdict(lambda:[0,0]); count=0
            for i,(x,label) in enumerate(read_train(z,entries[name][0],length)):
                count+=1;need(i in folds[name] and label==folds[name][i][0],f'{name}: label or index mismatch')
                if i not in selected: continue
                samples.append(dict(dataset=name,train_index=i,label=label,validation_fold=folds[name][i][1],series_length=length))
                for rep in range(REPLICATES):
                    for mech in MECHANISMS:
                        for pct,m in observed_masks(x,name,'TRAIN',i,rep,mech):
                            n_masks+=1; lost=length-m.bit_count(); counts[mech,pct][0]+=lost;counts[mech,pct][1]+=length
                            digest.update(json.dumps([name,i,rep,mech,pct,hex(m)],separators=(',',':')).encode()+b'\n')
                            for d in ds:
                                h=count_hist(m,length,d); a=agg[mech,pct,d]
                                for k in range(10): a[k]+=h[k]
            need(count==n,f'{name}: TRAIN count mismatch');read_count+=count
            for (mech,pct), (lost,total) in sorted(counts.items()):
                rates_rows.append(dict(dataset=name,mechanism=mech,requested_pct=pct,realized_pct=100*lost/total,missing_samples=lost,total_samples=total,mask_count=len(selected)*REPLICATES))
            for (mech,pct,d),h in sorted(agg.items()):
                windows=sum(h); total=84*windows
                v=sum(h[k]*COEFF[k][0] for k in range(10)); u=sum(h[k]*COEFF[k][1] for k in range(10));q=sum(h[k]*COEFF[k][2] for k in range(10))
                need(0<=v<=total and 0<=u<=total and -1e-9<=q<=v+1e-9,'Invalid support totals')
                if pct==0: need(v==total and u==0 and math.isclose(q,total),'Clean reference failed')
                records.append(dict(dataset=name,mechanism=mech,requested_pct=pct,dilation=d,series_length=length,windows=windows,kernel_windows=total,complete_window_fraction=h[9]/windows,empty_window_fraction=h[0]/windows,valid_kernel_fraction=v/total,raw_unbalanced_kernel_fraction=u/total,mean_effective_support=q/total,**{f'windows_observed_{k}':h[k] for k in range(10)}))
            print(f'[{j}/24] {name}: {len(selected)}/{n} TRAIN series audited, {len(ds)} dilations',flush=True)
    need(read_count==summary['development_train'],'Development TRAIN count mismatch')
    need(n_masks==len(samples)*REPLICATES*len(MECHANISMS)*len(RATES),'Mask count mismatch')
    metrics=['complete_window_fraction','empty_window_fraction','valid_kernel_fraction','raw_unbalanced_kernel_fraction','mean_effective_support']
    groups=defaultdict(list)
    for r in records: groups[r['dataset'],r['mechanism'],r['requested_pct']].append(r)
    by_dataset=[dict(dataset=n,mechanism=m,requested_pct=pct,n_dilations=len(rs),**{k:statistics.fmean(r[k] for r in rs) for k in metrics}) for (n,m,pct),rs in sorted(groups.items())]
    pooled=defaultdict(list)
    for r in by_dataset: pooled[r['mechanism'],r['requested_pct']].append(r)
    global_rows=[]
    for (m,pct),rs in sorted(pooled.items()):
        need(len(rs)==24,'Dataset aggregate mismatch')
        global_rows.append(dict(mechanism=m,requested_pct=pct,n_datasets=len(rs),**{k:statistics.fmean(r[k] for r in rs) for k in metrics}))
    settings=dict(seed=SEED,seed_namespace='maskrocket-v1',rates_pct=RATES,mechanisms=MECHANISMS,replicates=REPLICATES,audit_cap_per_dataset=AUDIT_CAP,selection='uniform sample without replacement of original TRAIN indices; diagnostic only',rate_rounding='nearest integer, half up; retain at least one observed sample',mask_policy='nested within mechanism and replicate; same original dataset, partition, index, replicate and mechanism yields same ordering',zero_rate_policy='identical clean mask repeated for each mechanism and replicate; not independent observations',block_policy='expand from uniformly random anchor; contiguous, not uniform block placement',intermittent_policy='up to four disjoint strata with contiguous growing losses, which may merge',value_dependent_policy='weighted sampling without replacement, weights 0.1 + absolute population-standardized amplitude; complete signal used only for synthetic mask generation',dilation_policy='powers of two plus maximum feasible dilation; diagnostic, not exact MiniROCKET schedule',padding_policy='valid unpadded windows only; padding handling reserved for operator implementation',kernel_policy='all 84 length-9 kernels with three +2 and six -1 taps',aggregation='pool windows within dataset/dilation, average dilations equally within dataset, then datasets equally',support_definition='q = 0.5/(1/n_positive + 1/n_negative) if both positive; else zero',imbalance_definition='raw observed weight sum != 0 (includes invalid nonempty windows); structural diagnostic, not measured feature error')
    with tempfile.TemporaryDirectory(dir=out,prefix='stage05_') as td:
        tmp=Path(td)
        for f,rs in [('audit_sample.csv',samples),('mask_rates.csv',rates_rows),('window_support_by_dilation.csv',records),('window_support_by_dataset.csv',by_dataset),('window_support_global.csv',global_rows)]:write_csv(tmp/f,rs)
        (tmp/'mask_config.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
        result=dict(script_version=VERSION,script_sha256=code_hash,archive_sha256=ah,protocol_summary_sha256=ph,development_datasets=len(dev),development_train_read=read_count,audit_series=len(samples),confirmatory_series_read=0,test_series_read=0,mask_realizations=n_masks,mask_stream_sha256=digest.hexdigest(),rates_pct=RATES,replicates=REPLICATES,mechanisms=MECHANISMS,global_diagnostic_at_50pct=[r for r in global_rows if r['requested_pct']==50],issues=[],mask_audit_verified=True,output_sha256={f.name:sha(f) for f in sorted(tmp.iterdir())})
        for f in tmp.iterdir(): f.replace(out/f.name)
        marker.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False));print('Outputs:',out.resolve())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--self-test',action='store_true');a=p.parse_args()
    try:
        if a.self_test:self_test()
        else:run(a.root)
    except (OSError,ValueError,KeyError,ArithmeticError) as e:p.exit(1,f'ERROR: {e}\nStage 05 did not complete.\n')
if __name__=='__main__':main()
