"""Stage 03: reproducible train-only characterization of the verified UCR112 archive.
Python 3.14; standard library only. Run from the project directory.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

VERSION = '1.0'
METRICS = ('mean', 'std', 'minimum', 'maximum', 'amplitude_range',
           'lag1_autocorrelation', 'normalized_roughness')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def quantile(sorted_values, p):
    if not sorted_values:
        return None
    h = (len(sorted_values) - 1) * p
    i = int(h)
    j = min(i + 1, len(sorted_values) - 1)
    return sorted_values[i] + (h-i)*(sorted_values[j]-sorted_values[i])


def summarize(values):
    x = sorted(v for v in values if v is not None)
    return dict(n_valid=len(x), n_undefined=len(values)-len(x),
                mean=statistics.fmean(x) if x else None,
                minimum=x[0] if x else None, p10=quantile(x, .1),
                p25=quantile(x, .25), median=quantile(x, .5),
                p75=quantile(x, .75), p90=quantile(x, .9),
                maximum=x[-1] if x else None)


def descriptors(x):
    n = len(x)
    lo, hi = min(x), max(x)
    # Explicit constant handling, including nonzero constants.
    if lo == hi:
        return dict(mean=lo, std=0.0, minimum=lo, maximum=hi,
                    amplitude_range=0.0, lag1_autocorrelation=None,
                    normalized_roughness=None)
    mu = statistics.fmean(x)
    c = [v-mu for v in x]
    e = math.fsum(v*v for v in c)
    require(math.isfinite(e) and e > 0, 'Numerically invalid centered energy')
    std = math.sqrt(e/n)
    acf = math.fsum(a*b for a,b in zip(c, c[1:]))/e
    rough = math.sqrt(math.fsum((b-a)**2 for a,b in zip(x,x[1:]))/(n-1))/std
    result = dict(mean=mu, std=std, minimum=lo, maximum=hi,
                  amplitude_range=hi-lo, lag1_autocorrelation=acf,
                  normalized_roughness=rough)
    require(all(math.isfinite(v) for v in result.values()), 'Nonfinite descriptor')
    return result


def read_train(z, entry, length):
    header = {}
    in_data = False
    with z.open(entry) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig') as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if not in_data:
                if line.lower() == '@data':
                    require(header.get('timestamps','').lower() == 'false', f'{entry}: timestamps')
                    require(header.get('univariate','').lower() == 'true', f'{entry}: not univariate')
                    require(header.get('classlabel','').lower().split()[:1] == ['true'], f'{entry}: no labels')
                    in_data = True
                elif line.startswith('@'):
                    parts = line[1:].split(maxsplit=1)
                    header[parts[0].lower()] = parts[1] if len(parts)>1 else ''
                continue
            require(line.count(':') == 1, f'{entry}:{lineno}: invalid format')
            values, label = line.rsplit(':', 1)
            label = label.strip()
            require(label not in ('','?'), f'{entry}:{lineno}: absent label')
            x = [float(v.strip()) for v in values.split(',')]
            require(len(x) == length and all(map(math.isfinite,x)), f'{entry}:{lineno}: invalid values/length')
            yield x, label
    require(in_data, f'{entry}: missing @data')


def run(zip_path, benchmark, out):
    csv_path = benchmark/'benchmark_112.csv'
    verified = json.loads((benchmark/'benchmark_verification.json').read_text(encoding='utf-8'))
    require(verified.get('benchmark_verified') is True and not verified.get('issues'), 'Stage 02 must pass first')
    archive_hash = sha(zip_path)
    csv_hash = sha(csv_path)
    require(archive_hash == verified['archive_sha256'], 'ZIP SHA-256 mismatch')
    require(csv_hash == verified['benchmark_csv_sha256'], 'Benchmark CSV SHA-256 mismatch')
    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len({r['dataset'] for r in rows}) == verified['reference_count'] == 112, 'Expected 112 unique datasets')
    require(sum(int(r['n_train']) for r in rows) == verified['n_train'], 'Train total mismatch')
    require(sum(int(r['n_test']) for r in rows) == verified['n_test'], 'Test metadata total mismatch')
    out.mkdir(parents=True, exist_ok=True)
    # Remove success marker before work. Other outputs are committed only after validation.
    (out/'characterization_summary.json').unlink(missing_ok=True)
    dataset_stats, distributions, class_stats = [], [], []
    series_fields = ['dataset','train_index','label','length','is_constant',*METRICS]
    with tempfile.TemporaryDirectory(prefix='stage03_', dir=out) as tmpname:
        tmp = Path(tmpname)
        with ZipFile(zip_path) as z, (tmp/'train_series_statistics.csv').open('w',encoding='utf-8-sig',newline='') as f:
            entries = defaultdict(list)
            for entry in z.infolist():
                if entry.is_dir() or '__MACOSX' in PurePosixPath(entry.filename).parts:
                    continue
                match = re.fullmatch(r'(.+)_TRAIN\.ts',PurePosixPath(entry.filename).name,re.I)
                if match:
                    entries[match.group(1)].append(entry)
            w = csv.DictWriter(f, fieldnames=series_fields)
            w.writeheader()
            for i,r in enumerate(sorted(rows,key=lambda a:a['dataset']),1):
                name = r['dataset']; length = int(r['min_length'])
                require(r['status']=='eligible' and length == int(r['max_length']) and length >= 9, f'{name}: invalid benchmark record')
                require(len(entries[name])==1, f'{name}: missing/duplicate TRAIN')
                print(f'[{i}/112] {name}', flush=True)
                labels = Counter(); values = {k:[] for k in METRICS}; constant = 0; n = 0
                for n,(x,label) in enumerate(read_train(z, entries[name][0], length),1):
                    d = descriptors(x); is_constant = d['std']==0.0
                    constant += is_constant; labels[label] += 1
                    for k in METRICS: values[k].append(d[k])
                    w.writerow(dict(dataset=name,train_index=n-1,label=label,length=length,is_constant=int(is_constant),**d))
                require(n == int(r['n_train']) and len(labels)==int(r['n_classes']) and min(labels.values(),default=0)==int(r['min_class_train']),f'{name}: train count/class mismatch')
                require(constant == int(r['constant_train']),f'{name}: constant count mismatch')
                require(n*length == int(r['total_values_train']),f'{name}: observation count mismatch')
                counts = list(labels.values()); entropy = -math.fsum((v/n)*math.log(v/n) for v in counts)/math.log(len(counts))
                a = dict(dataset=name,n_train=n,n_test_metadata=int(r['n_test']),series_length=length,n_classes=len(counts),train_observations=n*length,min_class_train=min(counts),max_class_train=max(counts),imbalance_ratio=max(counts)/min(counts),normalized_class_entropy=entropy,constant_train=constant,constant_fraction=constant/n)
                for k in METRICS:
                    s = summarize(values[k]); a[k+'_median'] = s['median']
                    distributions.append(dict(dataset=name,metric=k,**s))
                dataset_stats.append(a)
                for label,count in sorted(labels.items()):
                    class_stats.append(dict(dataset=name,label=label,n_train=count,proportion=count/n))
        require(sum(r['n_train'] for r in dataset_stats)==verified['n_train'],'Processed train total mismatch')
        write_csv(tmp/'dataset_characterization.csv',dataset_stats,list(dataset_stats[0]))
        write_csv(tmp/'descriptor_distributions.csv',distributions,list(distributions[0]))
        write_csv(tmp/'train_class_distribution.csv',class_stats,list(class_stats[0]))
        # Every dataset has equal weight in these summaries, not every series.
        aggregate = []
        for k in ['n_train','n_test_metadata','series_length','n_classes','imbalance_ratio','normalized_class_entropy','constant_fraction',*[m+'_median' for m in METRICS]]:
            aggregate.append(dict(metric=k,**summarize([r[k] for r in dataset_stats])))
        write_csv(tmp/'benchmark_distributions.csv',aggregate,list(aggregate[0]))
        result = dict(script_version=VERSION,python=platform.python_version(),archive_sha256=archive_hash,
                      benchmark_csv_sha256=csv_hash,datasets_processed=len(dataset_stats),
                      n_train_processed=sum(r['n_train'] for r in dataset_stats),
                      n_test_metadata=verified['n_test'],test_series_read=0,
                      total_train_observations=sum(r['train_observations'] for r in dataset_stats),
                      min_series_length=min(r['series_length'] for r in dataset_stats),
                      max_series_length=max(r['series_length'] for r in dataset_stats),
                      min_classes=min(r['n_classes'] for r in dataset_stats),
                      max_classes=max(r['n_classes'] for r in dataset_stats),
                      constant_train_series=sum(r['constant_train'] for r in dataset_stats),
                      datasets_with_constant_series=sum(r['constant_train']>0 for r in dataset_stats),
                      datasets_with_singleton_class=sum(r['min_class_train']==1 for r in dataset_stats),
                      descriptor_definitions={'std':'population standard deviation (ddof=0)',
                        'lag1_autocorrelation':'sum(centered[t]*centered[t+1])/sum(centered**2)',
                        'normalized_roughness':'RMS(first differences)/population std',
                        'constant_series':'exact equality of min and max; autocorrelation and roughness undefined',
                        'quantiles':'linear interpolation at (n-1)*p',
                        'benchmark_distributions':'equal weight per dataset; descriptor summaries use per-dataset medians'},
                      issues=[],characterization_verified=True)
        result['output_sha256'] = {p.name:sha(p) for p in sorted(tmp.glob('*.csv'))}
        for p in tmp.glob('*.csv'):
            p.replace(out/p.name)
        (out/'characterization_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))
    print('Outputs:',out.resolve())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip',type=Path,default=Path('Univariate2018_ts.zip'))
    p.add_argument('--benchmark',type=Path,default=Path('resultados/02_benchmark'))
    p.add_argument('--out',type=Path,default=Path('resultados/03_caracterizacion'))
    a = p.parse_args()
    try:
        run(a.zip,a.benchmark,a.out)
    except (OSError,ValueError,KeyError,ArithmeticError) as e:
        p.exit(1,f'ERROR: {e}\nStage 03 did not finish successfully.\n')

if __name__=='__main__':
    main()
