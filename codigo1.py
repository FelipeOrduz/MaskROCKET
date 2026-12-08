"""Audit original UCR .ts files directly from the official ZIP (no dependencies)."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, BadZipFile


def audit_split(z, name):
    lengths, labels = Counter(), Counter()
    missing = nonfinite = total = constant = empty = 0
    header = {}
    in_data = False
    with z.open(name) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig') as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if not in_data:
                if line.lower() == '@data':
                    in_data = True
                    if header.get('timestamps', '').lower() != 'false':
                        raise ValueError('Unsupported timestamps header')
                    if header.get('univariate', '').lower() != 'true':
                        raise ValueError('Not declared univariate')
                    if not header.get('classlabel', '').lower().startswith('true'):
                        raise ValueError('Missing classlabel declaration')
                elif line.startswith('@'):
                    parts = line[1:].split(maxsplit=1)
                    header[parts[0].lower()] = parts[1] if len(parts) == 2 else ''
                continue
            if line.count(':') != 1:
                raise ValueError(f'Unexpected row format at line {lineno}')
            values, label = line.rsplit(':', 1)
            label = label.strip()
            if not label or label == '?':
                raise ValueError(f'Missing class label at line {lineno}')
            labels[label] += 1
            tokens = values.split(',') if values.strip() else []
            lengths[len(tokens)] += 1
            total += len(tokens)
            lo, hi = math.inf, -math.inf
            for token in tokens:
                token = token.strip()
                if token in ('?', '') or token.lower() == 'nan':
                    missing += 1
                    continue
                try:
                    value = float(token)
                except ValueError as e:
                    raise ValueError(f'Invalid numeric token at line {lineno}: {token!r}') from e
                if math.isnan(value):
                    missing += 1
                elif not math.isfinite(value):
                    nonfinite += 1
                else:
                    lo, hi = min(lo, value), max(hi, value)
            if lo == math.inf:
                empty += 1
            elif lo == hi:
                constant += 1
    if not in_data or not labels:
        raise ValueError('Empty data or absent @data marker')
    return dict(n=sum(labels.values()), lengths=dict(sorted(lengths.items())),
                labels=dict(sorted(labels.items())), total=total, missing=missing,
                nonfinite=nonfinite, constant=constant, empty=empty, header=header)


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip', type=Path, default=Path('Univariate2018_ts.zip'))
    p.add_argument('--out', type=Path, default=Path('resultados/01_auditoria'))
    args = p.parse_args()
    if not args.zip.is_file():
        p.error(f'ZIP not found: {args.zip.resolve()}')
    args.out.mkdir(parents=True, exist_ok=True)
    with args.zip.open('rb') as f:
        archive_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    records, classes, errors, manifest = [], [], [], []
    pairs = defaultdict(lambda: defaultdict(list))
    with ZipFile(args.zip) as z:
        for entry in z.infolist():
            name = entry.filename
            if entry.is_dir() or '__MACOSX' in PurePosixPath(name).parts:
                continue
            match = re.fullmatch(r'(.+)_(TRAIN|TEST)\.ts', PurePosixPath(name).name, re.I)
            if match:
                dataset, split = match.groups()
                pairs[dataset][split.upper()].append(name)
        if not pairs:
            raise ValueError('No original TRAIN/TEST .ts file pairs found in ZIP')
        for i, (dataset, splits) in enumerate(sorted(pairs.items()), 1):
            print(f'[{i}/{len(pairs)}] {dataset}', flush=True)
            try:
                if any(len(splits.get(s, [])) != 1 for s in ('TRAIN', 'TEST')):
                    raise ValueError('Missing or duplicate TRAIN/TEST files')
                a, b = (audit_split(z, splits[s][0]) for s in ('TRAIN', 'TEST'))
                lengths = set(a['lengths']) | set(b['lengths'])
                train_classes, test_classes = set(a['labels']), set(b['labels'])
                reasons = []
                if len(lengths) != 1: reasons.append('unequal_length')
                if min(lengths) < 9: reasons.append('length_below_9')
                if a['missing'] + b['missing']: reasons.append('native_missing')
                if a['nonfinite'] + b['nonfinite']: reasons.append('infinite_values')
                if a['empty'] + b['empty']: reasons.append('no_finite_observations')
                if len(train_classes) < 2: reasons.append('fewer_than_two_train_classes')
                if test_classes - train_classes: reasons.append('unseen_test_classes')
                if train_classes - test_classes: reasons.append('train_classes_absent_in_test')
                row = dict(dataset=dataset, status='eligible' if not reasons else 'excluded',
                           reason=';'.join(reasons), n_train=a['n'], n_test=b['n'],
                           n_classes=len(train_classes | test_classes), min_length=min(lengths),
                           max_length=max(lengths), missing_train=a['missing'], missing_test=b['missing'],
                           total_values_train=a['total'], total_values_test=b['total'],
                           infinite_train=a['nonfinite'], infinite_test=b['nonfinite'],
                           constant_train=a['constant'], constant_test=b['constant'],
                           min_class_train=min(a['labels'].values()), min_class_test=min(b['labels'].values()))
                records.append(row)
                for label in sorted(train_classes | test_classes):
                    classes.append(dict(dataset=dataset, label=label,
                                        n_train=a['labels'].get(label, 0), n_test=b['labels'].get(label, 0)))
                manifest.append(dict(dataset=dataset, status=row['status'], reason=row['reason'],
                                     train_file=splits['TRAIN'][0], test_file=splits['TEST'][0],
                                     train=a, test=b))
            except (ValueError, OSError, UnicodeError, BadZipFile) as e:
                errors.append(dict(dataset=dataset, error=str(e)))
                records.append(dict(dataset=dataset, status='error', reason=str(e)))
    fields = ['dataset','status','reason','n_train','n_test','n_classes','min_length','max_length',
              'missing_train','missing_test','total_values_train','total_values_test','infinite_train',
              'infinite_test','constant_train','constant_test','min_class_train','min_class_test']
    write_csv(args.out / 'dataset_summary.csv', records, fields)
    write_csv(args.out / 'class_distribution.csv', classes, ['dataset','label','n_train','n_test'])
    write_csv(args.out / 'audit_errors.csv', errors, ['dataset','error'])
    write_csv(args.out / 'eligible_datasets.csv', [r for r in records if r['status']=='eligible'], fields)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    counts = Counter(r['status'] for r in records)
    summary = dict(archive=args.zip.name, archive_sha256=archive_hash,
                   python=sys.version, discovered=len(pairs), eligible=counts['eligible'],
                   excluded=counts['excluded'], errors=counts['error'],
                   expected_original_datasets=128, reference_benchmark_count=112,
                   ready_for_reference_list_verification=(len(pairs)==128 and counts['error']==0))
    (args.out / 'audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\n' + json.dumps(summary, indent=2))
    print(f'Outputs: {args.out.resolve()}')
    if errors or len(pairs)!=128:
        print('WARNING: Inspect archive structure/errors before freezing cohort.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
