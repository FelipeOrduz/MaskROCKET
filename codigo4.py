"""Stage 04: freeze a group-aware development/confirmation split of UCR112.
Standard library only; no archive series or TEST read. Run in project directory.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

VERSION = '1.0'
SEED = 2026
N_DEV = 24
FOLDS = 5
TRIALS = 20000
FEATURES = ('series_length','n_train','n_classes','imbalance_ratio',
            'lag1_autocorrelation_median','normalized_roughness_median')
# Conservative grouping by known/likely related tasks or variants. Not an
# exhaustive provenance audit. Broader groupings intentionally err on caution.
FAMILIES = {
    'ford': 'FordA FordB',
    'gunpoint': 'GunPoint GunPointAgeSpan GunPointMaleVersusFemale GunPointOldVersusYoung',
    'uwave': 'UWaveGestureLibraryAll UWaveGestureLibraryX UWaveGestureLibraryY UWaveGestureLibraryZ',
    'cricket': 'CricketX CricketY CricketZ',
    'freezer': 'FreezerRegularTrain FreezerSmallTrain',
    'mixed_shapes': 'MixedShapesRegularTrain MixedShapesSmallTrain',
    'insect_epg': 'InsectEPGRegularTrain InsectEPGSmallTrain',
    'phalanx': 'DistalPhalanxOutlineCorrect DistalPhalanxOutlineAgeGroup DistalPhalanxTW MiddlePhalanxOutlineCorrect MiddlePhalanxOutlineAgeGroup MiddlePhalanxTW ProximalPhalanxOutlineCorrect ProximalPhalanxOutlineAgeGroup ProximalPhalanxTW PhalangesOutlinesCorrect',
    'face': 'FaceAll FaceFour FacesUCR',
    'ecg': 'ECG200 ECG5000 ECGFiveDays TwoLeadECG CinCECGTorso NonInvasiveFetalECGThorax1 NonInvasiveFetalECGThorax2',
    'eog': 'EOGHorizontalSignal EOGVerticalSignal',
    'pig_pressure': 'PigAirwayPressure PigArtPressure PigCVP',
    'semg': 'SemgHandGenderCh2 SemgHandMovementCh2 SemgHandSubjectCh2',
    'sony_aibo': 'SonyAIBORobotSurface1 SonyAIBORobotSurface2',
    'toe': 'ToeSegmentation1 ToeSegmentation2',
    'worms': 'Worms WormsTwoClass',
    'lightning': 'Lightning2 Lightning7',
    'appliances': 'LargeKitchenAppliances SmallKitchenAppliances RefrigerationDevices ScreenType ElectricDevices',
    'words': 'FiftyWords WordSynonyms',
}

def need(ok, msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def write_csv(p, rows, fields):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def load_json(p): return json.loads(p.read_text(encoding='utf-8-sig'))

def index(rows):
    d={r['dataset']:r for r in rows}
    need(len(d)==len(rows),'Duplicate dataset record'); return d

def group_names(names):
    g={}
    for family, members in FAMILIES.items():
        for n in members.split():
            need(n in names and n not in g, f'Invalid family member: {n}')
            g[n]=family
    return {n:g.get(n,'single:'+n) for n in names}

def midranks(vals):
    # Ties share the same normalized rank; no arbitrary tie-breaking.
    ordered=sorted(vals,key=lambda n:(vals[n],n)); result={}; i=0
    while i<len(ordered):
        j=i+1
        while j<len(ordered) and vals[ordered[j]]==vals[ordered[i]]: j+=1
        rank=(i+j-1)/2/(len(ordered)-1)
        for n in ordered[i:j]: result[n]=rank
        i=j
    return result

def select(rows):
    names=sorted(rows); groups=group_names(names); members=defaultdict(list)
    for n in names: members[groups[n]].append(n)
    eligible=[g for g in sorted(members) if all(int(rows[n]['min_class_train'])>=FOLDS for n in members[g])]
    need(sum(len(members[g]) for g in eligible)>=N_DEV,'Insufficient development candidates')
    ranks={k:midranks({n:float(rows[n][k]) for n in names}) for k in FEATURES}
    # Balance marginal rank distributions: mean rank and four rank-bin frequencies.
    def vector(n):
        a=[]
        for k in FEATURES:
            r=ranks[k][n]; b=min(3,int(4*r))
            a.extend([r,*[float(b==i) for i in range(4)]])
        return a
    vectors={n:vector(n) for n in names}; dim=len(FEATURES)*5
    total=[sum(v[i] for v in vectors.values())/len(names) for i in range(dim)]
    gv={g:[sum(vectors[n][i] for n in members[g]) for i in range(dim)] for g in eligible}
    rng=random.Random(SEED); best=None; best_groups=None; candidates=0
    for _ in range(TRIALS):
        order=eligible[:]; rng.shuffle(order); selected=[]; count=0
        for g in order:
            size=len(members[g])
            if count+size<=N_DEV: selected.append(g); count+=size
            if count==N_DEV: break
        if count!=N_DEV: continue
        candidates+=1
        sums=[0.0]*dim
        for g in sorted(selected):
            for i,v in enumerate(gv[g]): sums[i]+=v
        score=sum((s/N_DEV-t)**2 for s,t in zip(sums,total))/dim
        key=(score,tuple(sorted(selected)))
        if best is None or key<best: best=key; best_groups=set(selected)
    need(best_groups is not None,'No exact 24-dataset grouped split found')
    dev={n for n in names if groups[n] in best_groups}
    need(len(dev)==N_DEV and len(names)-len(dev)==88,'Unexpected split sizes')
    need(not ({groups[n] for n in dev}&{groups[n] for n in names if n not in dev}),'Family leakage')
    return dev,groups,best[0],candidates,ranks

def fold_rows(series, rows, dev):
    by_dataset=defaultdict(lambda:defaultdict(list)); seen=defaultdict(set)
    for r in series:
        n=r['dataset']; need(n in rows,'Unknown dataset in series statistics')
        i=int(r['train_index']); need(0<=i<int(rows[n]['n_train']),'Invalid training index')
        need(i not in seen[n],'Duplicate training index'); seen[n].add(i)
        if n in dev: by_dataset[n][r['label']].append(i)
    need(all(len(seen[n])==int(rows[n]['n_train']) for n in rows),'Training index coverage mismatch')
    out=[]
    for n in sorted(dev):
        labels=by_dataset[n]
        need(len(labels)==int(rows[n]['n_classes']),'Development label count mismatch')
        need(min(map(len,labels.values()))==int(rows[n]['min_class_train']) and min(map(len,labels.values()))>=FOLDS,'Invalid development class support')
        offset=0
        for label,indices in sorted(labels.items()):
            indices=sorted(indices)
            local_seed=int.from_bytes(hashlib.sha256(json.dumps([SEED,n,label],ensure_ascii=False).encode()).digest()[:8],'big')
            random.Random(local_seed).shuffle(indices)
            for j,i in enumerate(indices): out.append(dict(dataset=n,train_index=i,label=label,validation_fold=(j+offset)%FOLDS))
            offset=(offset+len(indices))%FOLDS
    out.sort(key=lambda r:(r['dataset'],r['train_index']))
    return out

def run(root):
    b=root/'resultados/02_benchmark'; c=root/'resultados/03_caracterizacion'; out=root/'resultados/04_protocolo'
    out.mkdir(parents=True,exist_ok=True); marker=out/'protocol_summary.json'
    # A completed protocol is immutable by default: verify and return it.
    bv=load_json(b/'benchmark_verification.json'); cv=load_json(c/'characterization_summary.json')
    need(bv.get('benchmark_verified') is True and not bv['issues'],'Stage 02 not verified')
    need(cv.get('characterization_verified') is True and not cv['issues'] and cv['test_series_read']==0,'Stage 03 not verified')
    ah=sha(root/'Univariate2018_ts.zip'); bh=sha(b/'benchmark_112.csv')
    need(ah==bv['archive_sha256']==cv['archive_sha256'],'Archive hash mismatch')
    need(bh==bv['benchmark_csv_sha256']==cv['benchmark_csv_sha256'],'Benchmark hash mismatch')
    for f,h in cv['output_sha256'].items(): need(sha(c/f)==h,f'Characterization hash mismatch: {f}')
    char_hash=cv['output_sha256']['dataset_characterization.csv']
    if marker.exists():
        old=load_json(marker)
        need(old.get('protocol_verified') is True and old['archive_sha256']==ah and old['benchmark_csv_sha256']==bh and old['characterization_input_sha256']==cv['output_sha256'],'Existing protocol conflicts with inputs; refusing to overwrite')
        for f,h in old['output_sha256'].items(): need(sha(out/f)==h,f'Frozen output changed: {f}')
        print(json.dumps(old,indent=2)); print('Existing frozen protocol verified:',out.resolve()); return old
    rows=index(read_csv(c/'dataset_characterization.csv')); bench=index(read_csv(b/'benchmark_112.csv'))
    need(len(rows)==112 and set(rows)==set(bench),'Benchmark membership mismatch')
    for n,r in rows.items():
        for a,bb in [('n_train','n_train'),('n_test_metadata','n_test'),('series_length','min_length'),('n_classes','n_classes'),('min_class_train','min_class_train')]:
            need(int(r[a])==int(bench[n][bb]),f'{n}: mismatch {a}')
        need(all(math.isfinite(float(r[k])) for k in FEATURES),f'{n}: nonfinite selection descriptor')
    need(sum(int(r['n_train']) for r in rows.values())==cv['n_train_processed']==bv['n_train'],'Train count mismatch')
    dev,groups,score,candidates,ranks=select(rows)
    folds=fold_rows(read_csv(c/'train_series_statistics.csv'),rows,dev)
    need(len(folds)==sum(int(rows[n]['n_train']) for n in dev),'Fold count mismatch')
    support=defaultdict(Counter)
    for r in folds: support[(r['dataset'],r['label'])][r['validation_fold']]+=1
    need(all(set(v)==set(range(FOLDS)) and max(v.values())-min(v.values())<=1 for v in support.values()),'Invalid stratification')
    assigned=[dict(dataset=n,role='development' if n in dev else 'confirmatory',family=groups[n],**{k:rows[n][k] for k in ('n_train','n_test_metadata','min_class_train',*FEATURES)}) for n in sorted(rows)]
    # n_train appears twice in the tuple but dictionary keys remain unique.
    balance=[]
    for k in FEATURES:
        for role, ns in [('all',set(rows)),('development',dev),('confirmatory',set(rows)-dev)]:
            vals=[float(rows[n][k]) for n in sorted(ns)]
            balance.append(dict(feature=k,role=role,n=len(vals),minimum=min(vals),median=statistics.median(vals),maximum=max(vals),mean_normalized_rank=statistics.fmean(ranks[k][n] for n in sorted(ns))))
    settings=dict(seed=SEED,development_datasets=N_DEV,confirmatory_datasets=88,development_cv_folds=FOLDS,selection_trials=TRIALS,selection_features=FEATURES,selection_objective='mean squared deviation of marginal normalized midranks and four rank-bin frequencies versus all 112 datasets',development_group_eligibility='every member has at least five TRAIN observations per class',family_policy='conservative task-name groups; not exhaustive provenance verification',test_policy='official TEST for confirmatory evaluation only after method and hyperparameters are frozen; development uses official TRAIN folds only',fold_policy='validation_fold 0..4; train on the other four folds; all transforms fitted on fold training only; masks generated after splitting; refit on full official TRAIN for final evaluation',singleton_policy='retain in confirmation; use frozen hyperparameters, no mandatory per-dataset stratified CV',method_status='operator, mask generators, and classifier hyperparameters not yet frozen; freeze in subsequent development stages before any confirmatory results',families=FAMILIES)
    with tempfile.TemporaryDirectory(dir=out,prefix='stage04_') as td:
        tmp=Path(td)
        write_csv(tmp/'dataset_split.csv',assigned,list(assigned[0]))
        write_csv(tmp/'development_24.csv',[r for r in assigned if r['role']=='development'],list(assigned[0]))
        write_csv(tmp/'confirmatory_88.csv',[r for r in assigned if r['role']=='confirmatory'],list(assigned[0]))
        write_csv(tmp/'development_cv_folds.csv',folds,list(folds[0]))
        write_csv(tmp/'split_balance.csv',balance,list(balance[0]))
        (tmp/'protocol_config.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
        hashes={p.name:sha(p) for p in sorted(tmp.iterdir())}
        result=dict(script_version=VERSION,archive_sha256=ah,benchmark_csv_sha256=bh,characterization_csv_sha256=char_hash,characterization_input_sha256=cv['output_sha256'],seed=SEED,development_count=len(dev),confirmatory_count=len(rows)-len(dev),development_train=sum(int(rows[n]['n_train']) for n in dev),confirmatory_train=sum(int(rows[n]['n_train']) for n in rows if n not in dev),development_folds=FOLDS,development_family_count=len({groups[n] for n in dev}),confirmatory_family_count=len({groups[n] for n in rows if n not in dev}),cross_split_family_overlap=[],development_datasets=sorted(dev),development_fold_rows=len(folds),selection_candidates=candidates,selection_score=score,test_series_read=0,issues=[],protocol_verified=True,output_sha256=hashes)
        for p in tmp.iterdir(): p.replace(out/p.name)
        marker.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False)); print('Outputs:',out.resolve()); return result

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.')); a=p.parse_args()
    try: run(a.root)
    except (OSError,ValueError,KeyError,ArithmeticError) as e: p.exit(1,f'ERROR: {e}\nStage 04 did not finish successfully.\n')

if __name__=='__main__': main()
