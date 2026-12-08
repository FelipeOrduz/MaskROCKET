"""Stage 16 recovery 1.0: preserve frozen manifest/checkpoints and exact data.
Only aeon 1.4.0's low-variance input rejection is relaxed, in this process.
All other validation, transformations, models, masks and parity checks remain.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
import numpy as np

VERSION = '1.0'
EXPECTED_MANIFEST = '8641cf3e24f0c5a2bdf5fd76453c5a02e7a7e37f7a94ed0708a6dd2f554d4a74'
EXPECTED_STAGE16 = 'a8fd4423e139fc693a4a59cd49b5e58b04ea4ddc1d4afdd4905e9b82fc71ec90'
PREFIX = 'Input collection has too little variation: std <= '

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)

def relaxed(original, record):
    def check(X, *args, **kwargs):
        try:
            return original(X, *args, **kwargs)
        except ValueError as exc:
            # Do not suppress any other error or alter any input value.
            if not str(exc).startswith(PREFIX):
                raise
            if not (isinstance(X, np.ndarray) and X.ndim in (2, 3)
                    and np.issubdtype(X.dtype, np.floating) and np.isfinite(X).all()):
                raise
            threshold = args[0] if args else kwargs.get('threshold', 1e-7)
            if threshold != 1e-7:
                raise
            record(str(exc), X.shape)
            return True
    return check

@contextmanager
def installed(record):
    import aeon
    from aeon.base import _base_collection as bc
    require(aeon.__version__ == '1.4.0', 'Expected aeon 1.4.0; do not upgrade.')
    original = bc.check_collection_variance
    bc.check_collection_variance = relaxed(original, record)
    try:
        yield
    finally:
        bc.check_collection_variance = original

def local_test():
    events = []
    def fake(x):
        if not np.isfinite(x).all():
            raise ValueError('NaN input')
        if np.std(x) <= 1e-7:
            raise ValueError(PREFIX + '1e-07 for test')
        return True
    check = relaxed(fake, lambda msg, shape: events.append((msg, shape)))
    x = np.array([[1e-9, 2e-9]], dtype=np.float32); old = x.copy()
    require(check(x) and np.array_equal(x, old) and len(events) == 1, 'Low variance test')
    require(check(np.array([[1., 2.]])) and len(events) == 1, 'Normal test')
    try:
        check(np.array([[np.nan]]))
    except ValueError as exc:
        require(str(exc) == 'NaN input', 'Wrong exception')
    else:
        raise RuntimeError('Other error suppressed')
    print('Local tests passed: input unchanged, normal validation preserved, unrelated errors propagate.')

def integration_test(stage):
    from aeon.base import _base_collection as bc
    from threadpoolctl import threadpool_limits
    import numba
    local_test()
    rng = np.random.default_rng(2026)
    xt = rng.normal(size=(20, 37)).astype(np.float32)
    yt = np.array(['a', 'b'] * 10)
    ordinary = rng.normal(size=(3, 37))
    low = ordinary.copy(); low[1] = np.linspace(-1e-9, 1e-9, 37)
    mask = np.ones(low.shape, dtype=bool); mask[1, 1::2] = False
    raw = np.where(mask, low, np.nan)
    events = []
    numba.set_num_threads(stage.JOBS)
    with threadpool_limits(limits=stage.JOBS):
        try:
            bc.check_collection_variance(low[:, None, :].astype(np.float32))
        except ValueError as exc:
            require(str(exc).startswith(PREFIX), 'Unexpected validator error')
        else:
            raise RuntimeError('Synthetic low-variance input did not reproduce original rejection')
        for group in ('core',) + stage.EXTERNAL + ('dtw',):
            predict = stage.fit_group(group, xt, yt)
            normal_mask = np.ones(ordinary.shape, bool)
            baseline = predict(ordinary, normal_mask)
            with installed(lambda msg, shape: events.append((group, msg, shape))):
                replay = predict(ordinary, normal_mask)
                result = predict(raw, mask)
            require(all(np.array_equal(baseline[k], replay[k]) for k in baseline), 'Ordinary predictions changed: '+group)
            require(set(result) == set(baseline) and all(np.asarray(p).shape == (3,) and set(p) <= set(yt) for p in result.values()), 'Invalid predictions: '+group)
            print('Recovery integration test passed:', group, flush=True)
    require(any(e[0]=='core' for e in events), 'Core did not exercise recovery')
    print('Integration passed: low-variance case accepted; ordinary predictions unchanged; no UCR data accessed.', flush=True)

def run(root, stage):
    out = root / 'resultados' / '16_confirmatorio'
    manifest = out / 'confirmatory_config.json'
    require(manifest.is_file() and sha(manifest) == EXPECTED_MANIFEST, 'Original manifest missing/changed; no files modified.')
    config = json.loads(manifest.read_text(encoding='utf-8'))
    require(sha(root/'codigo16.py') == config['script_sha256'] == EXPECTED_STAGE16, 'Original codigo16.py changed; no files modified.')
    ck = out / 'checkpoints'
    files = sorted(ck.glob('*.json'))
    require(files, 'No checkpoints found; check project folder.')
    for file in files:
        obj = json.loads(file.read_text(encoding='utf-8'))
        require(obj['config_sha256'] == EXPECTED_MANIFEST, 'Checkpoint manifest mismatch: '+file.name)
    print(f'Existing checkpoint files verified: {len(files)}. No completed group will be recomputed.', flush=True)
    audit = out / 'variance_recovery.jsonl'
    context = {}
    def log(event, **fields):
        row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **fields)
        with audit.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    log('resume', version=VERSION, launcher_sha256=sha(Path(__file__)), manifest_sha256=EXPECTED_MANIFEST,
        existing_checkpoints=len(files), policy='Only finite float ndarray rejected by aeon low-variance validation at default threshold is allowed unchanged. Other errors propagate. No changes to frozen algorithm.')
    original_evaluate, original_masks = stage.evaluate, stage.masks
    def evaluate(name, group, *args, **kwargs):
        context.clear(); context.update(dataset=name, group=group, phase='fit')
        return original_evaluate(name, group, *args, **kwargs)
    def masks(x, name, mech, pct, rep, start=0, cache=None):
        context.update(phase='predict', mechanism=mech, requested_pct=pct, replicate=rep, batch_start=start)
        return original_masks(x, name, mech, pct, rep, start, cache)
    def record(message, shape):
        log('low_variance_accepted', **context, input_shape=list(shape), original_error=message)
        print('Low-variance input retained unchanged:', context, flush=True)
    oldargv = sys.argv[:]
    stage.evaluate, stage.masks = evaluate, masks
    try:
        with installed(record):
            sys.argv = [str(root/'codigo16.py'), '--root', str(root)]
            stage.main()
        log('completed', manifest_sha256=sha(manifest))
    except BaseException as exc:
        log('interrupted', error_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        stage.evaluate, stage.masks = original_evaluate, original_masks
        sys.argv = oldargv

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    g = p.add_mutually_exclusive_group(); g.add_argument('--self-test', action='store_true'); g.add_argument('--local-test', action='store_true')
    args = p.parse_args()
    if args.local_test:
        local_test()
    else:
        import codigo16 as stage
        if args.self_test:
            integration_test(stage)
        else:
            run(args.root.resolve(), stage)
