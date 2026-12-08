"""Verify UCR112 membership and report cross-validation constraints separately (v2)."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

# Reference: aeon/datasets/tsc_datasets.py, univariate_equal_length.
# HIVE-COTE 2.0, section 4, DOI: 10.1007/s10994-021-06057-9.
REFERENCE = '''ACSF1 Adiac ArrowHead Beef BeetleFly BirdChicken BME Car CBF Chinatown
ChlorineConcentration CinCECGTorso Coffee Computers CricketX CricketY CricketZ Crop
DiatomSizeReduction DistalPhalanxOutlineCorrect DistalPhalanxOutlineAgeGroup DistalPhalanxTW
Earthquakes ECG200 ECG5000 ECGFiveDays ElectricDevices EOGHorizontalSignal EOGVerticalSignal
EthanolLevel FaceAll FaceFour FacesUCR FiftyWords Fish FordA FordB FreezerRegularTrain
FreezerSmallTrain GunPoint GunPointAgeSpan GunPointMaleVersusFemale GunPointOldVersusYoung
Ham HandOutlines Haptics Herring HouseTwenty InlineSkate InsectEPGRegularTrain
InsectEPGSmallTrain InsectWingbeatSound ItalyPowerDemand LargeKitchenAppliances Lightning2
Lightning7 Mallat Meat MedicalImages MiddlePhalanxOutlineCorrect MiddlePhalanxOutlineAgeGroup
MiddlePhalanxTW MixedShapesRegularTrain MixedShapesSmallTrain MoteStrain NonInvasiveFetalECGThorax1
NonInvasiveFetalECGThorax2 OliveOil OSULeaf PhalangesOutlinesCorrect Phoneme PigAirwayPressure
PigArtPressure PigCVP Plane PowerCons ProximalPhalanxOutlineCorrect ProximalPhalanxOutlineAgeGroup
ProximalPhalanxTW RefrigerationDevices Rock ScreenType SemgHandGenderCh2 SemgHandMovementCh2
SemgHandSubjectCh2 ShapeletSim ShapesAll SmallKitchenAppliances SmoothSubspace SonyAIBORobotSurface1
SonyAIBORobotSurface2 StarLightCurves Strawberry SwedishLeaf Symbols SyntheticControl ToeSegmentation1
ToeSegmentation2 Trace TwoLeadECG TwoPatterns UMD UWaveGestureLibraryAll UWaveGestureLibraryX
UWaveGestureLibraryY UWaveGestureLibraryZ Wafer Wine WordSynonyms Worms WormsTwoClass Yoga'''.split()
VARIABLE = '''AllGestureWiimoteX AllGestureWiimoteY AllGestureWiimoteZ GestureMidAirD1 GestureMidAirD2
GestureMidAirD3 GesturePebbleZ1 GesturePebbleZ2 PickupGestureWiimoteZ PLAID ShakeGestureWiimoteZ'''.split()
MISSING = 'DodgerLoopDay DodgerLoopGame DodgerLoopWeekend MelbournePedestrian'.split()
SOURCE = 'https://github.com/aeon-toolkit/aeon/blob/main/aeon/datasets/tsc_datasets.py'
DOI = 'https://doi.org/10.1007/s10994-021-06057-9'


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, default=Path('resultados/01_auditoria'))
    p.add_argument('--zip', type=Path, default=Path('Univariate2018_ts.zip'))
    p.add_argument('--out', type=Path, default=Path('resultados/02_benchmark'))
    args = p.parse_args()
    ref = set(REFERENCE)
    excluded = {**dict.fromkeys(VARIABLE, 'reference_variable_length'),
                **dict.fromkeys(MISSING, 'reference_native_missing'),
                'Fungi': 'reference_single_training_case_per_class'}
    assert len(REFERENCE) == len(ref) == 112 and len(excluded) == 16 and not ref.intersection(excluded)
    expected = ref | set(excluded)
    with (args.audit / 'dataset_summary.csv').open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    required = {'dataset','status','reason','n_train','n_test','n_classes','min_length','max_length','min_class_train','missing_train','missing_test','infinite_train','infinite_test'}
    if not fields or not required.issubset(fields):
        raise ValueError('Unexpected audit CSV columns. Use the output of codigo1.py.')
    summary = json.loads((args.audit / 'audit_summary.json').read_text(encoding='utf-8'))
    with args.zip.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    counts = Counter(r['dataset'] for r in rows)
    statuses = Counter(r['status'] for r in rows)
    local = set(counts)
    eligible = {r['dataset'] for r in rows if r['status']=='eligible'}
    issues = []
    if digest != summary['archive_sha256']:
        issues.append('ZIP SHA-256 differs from stage 1')
    if any(n != 1 for n in counts.values()):
        issues.append('Duplicate dataset names')
    if local != expected:
        issues.append('Archive dataset names differ from the reference collection')
    if len(rows) != 128 or summary['discovered'] != 128 or not summary['ready_for_reference_list_verification']:
        issues.append('Stage 1 is incomplete')
    if any(statuses[k] != summary[k] for k in ('eligible','excluded','errors') if k != 'errors') or statuses['error'] != summary['errors'] or statuses['error']:
        issues.append('Stage 1 status counts do not match or contain errors')
    missing_ref = sorted(ref - eligible)
    extra = sorted(eligible - ref)
    if missing_ref:
        issues.append('At least one reference dataset is not locally eligible')
    if extra != ['Fungi']:
        issues.append('Unexpected additional eligible datasets; inspect before freezing')
    indexed = {r['dataset']:r for r in rows}
    cv_constraints = []
    for name in sorted(ref & eligible):
        r = indexed[name]
        if (int(r['min_length']) != int(r['max_length']) or int(r['min_length']) < 9
            or int(r['min_class_train']) < 1 or int(r['n_classes']) < 2
            or int(r['n_train']) < int(r['n_classes']) or int(r['n_test']) < 1
            or any(int(r[k]) != 0 for k in ('missing_train','missing_test','infinite_train','infinite_test'))):
            issues.append(f'Reference dataset violates numeric eligibility: {name}')
        min_count = int(r['min_class_train'])
        cv_constraints.append(dict(dataset=name, min_class_train=min_count,
                                   stratified_2fold_possible=min_count >= 2,
                                   stratified_5fold_possible=min_count >= 5,
                                   max_folds_all_classes=min_count if min_count >= 2 else 0))
    if 'Fungi' in indexed and indexed['Fungi']['status']=='eligible':
        r = indexed['Fungi']
        if int(r['min_class_train']) != 1 or int(r['n_train']) != int(r['n_classes']):
            issues.append('Fungi does not match the published one-case-per-class condition')
    for name in VARIABLE:
        if name in indexed and 'unequal_length' not in indexed[name]['reason'].split(';'):
            issues.append(f'Expected unequal length not verified: {name}')
    for name in MISSING:
        if name in indexed and 'native_missing' not in indexed[name]['reason'].split(';'):
            issues.append(f'Expected native missing values not verified: {name}')
    args.out.mkdir(parents=True, exist_ok=True)
    comparison = [dict(dataset=n, reference_status='included' if n in ref else excluded.get(n,'unknown'),
                       local_status=indexed.get(n,{}).get('status','absent'),
                       local_reason=indexed.get(n,{}).get('reason','')) for n in sorted(expected|local)]
    write_csv(args.out/'reference_comparison.csv', comparison, ['dataset','reference_status','local_status','local_reason'])
    write_csv(args.out/'cv_constraints.csv', cv_constraints,
              ['dataset','min_class_train','stratified_2fold_possible',
               'stratified_5fold_possible','max_folds_all_classes'])
    ready = not issues
    result = dict(script_version='2.1', archive_sha256=digest, reference_source=SOURCE, reference_publication=DOI,
                  reference_count=len(ref), local_eligible=len(eligible), matched_eligible=len(ref&eligible),
                  extra_eligible=extra, reference_not_eligible=missing_ref,
                  archive_missing=sorted(expected-local), archive_unexpected=sorted(local-expected),
                  singleton_class_datasets=[r['dataset'] for r in cv_constraints if r['min_class_train']==1],
                  datasets_without_fully_stratified_5fold=[r['dataset'] for r in cv_constraints if not r['stratified_5fold_possible']],
                  cv_policy='Benchmark membership is independent of CV feasibility; no test-set tuning.',
                  issues=issues, benchmark_verified=ready)
    frozen = args.out/'benchmark_112.csv'
    if ready:
        selected = [indexed[n] for n in sorted(ref)]
        write_csv(frozen, selected, fields)
        result.update(n_train=sum(int(r['n_train']) for r in selected),
                      n_test=sum(int(r['n_test']) for r in selected),
                      min_series_length=min(int(r['min_length']) for r in selected),
                      max_series_length=max(int(r['max_length']) for r in selected),
                      benchmark_csv_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())
    elif frozen.exists():
        # Prevent stale verified output from being consumed downstream.
        frozen.unlink()
    (args.out/'benchmark_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    print('Outputs:',args.out.resolve())
    return 0 if ready else 1


if __name__=='__main__':
    raise SystemExit(main())
