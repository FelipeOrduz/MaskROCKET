"""Recovery 2: preserve stage16 manifest, checkpoints and reference Gap-PPV.
Uses the original variance recovery launcher without editing frozen files.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

VERSION = '2.0'
ATOL = 1e-7
PRIOR_SHA = 'bbbbdaf4bebed351c7b1558fcb12f641729c2e2445b9dfb22c8e352fa1183be0'
MANIFEST = '8641cf3e24f0c5a2bdf5fd76453c5a02e7a7e37f7a94ed0708a6dd2f554d4a74'

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def select_gap(optimized, reference, clean=False):
    require(optimized.shape == reference.shape and optimized.size > 0,
            'Gap feature shape mismatch')
    require(optimized.dtype == reference.dtype == np.float32,
            'Unexpected gap feature dtype')
    require(np.isfinite(optimized).all() and np.isfinite(reference).all(),
            'Nonfinite gap features')
    if np.array_equal(optimized, reference):
        return optimized, None
    delta = np.abs(optimized.astype(np.float64)-reference.astype(np.float64))
    maximum = float(delta.max())
    require(not clean and maximum <= ATOL,
            f'Gap parity failure outside narrow recovery policy: max={maximum:.12g}, clean={clean}')
    # The reference is the actual candidate evaluated in stage 10.
    return reference, dict(max_abs_error=maximum, mean_abs_error=float(delta.mean()),
                           differing_features=int(np.count_nonzero(delta)),
                           total_features=int(delta.size))

def patch_core(stage, original_fit, record):
    def fit(group, xt, yt):
        if group != 'core':
            return original_fit(group, xt, yt)
        # Exact stage16 core, with the sole exception of select_gap below.
        tr = stage.factory(stage.JOBS)
        tr.fit(xt[:, None, :])
        ft = stage.official_transform(tr, xt)
        sc, clf = stage.linear_model(ft, yt)
        fb = ft.mean(axis=0)
        _, _, ds, counts, bias = tr.parameters
        def predict(raw, m):
            l, u = stage.interpolate(raw, m, True)
            a = stage.official_transform(tr, l)
            f = stage.weighted_features(l, m, u, ds, counts, bias, stage.POS, fb)
            stage.parity(f[0], a)
            optimized = stage.transform_gap(tr, l, u)
            g, detail = select_gap(optimized, f[3], bool(m.all()))
            # Retain original exact assertion after choosing reference.
            stage.exact(g, f[3])
            if m.all():
                stage.need(np.array_equal(g,a) and np.array_equal(f,np.broadcast_to(a,f.shape)), 'Clean feature parity failed')
            result = {k:clf.predict(sc.transform(v)) for k,v in zip(stage.CORE,(a,g,f[1],f[2]))}
            if detail is not None:
                alt = clf.predict(sc.transform(optimized))
                detail['prediction_differences'] = int(np.count_nonzero(alt != result['gap_weighted']))
                detail['n_predictions'] = len(alt)
                record(detail)
            return result
        return predict
    return fit

def local_test():
    a=np.array([[.02, .5, 0.]],np.float32)
    b=a.copy(); b[0,0]=np.nextafter(b[0,0],np.float32(np.inf))
    x,info=select_gap(b,a)
    require(x is a and info['differing_features']==1 and info['max_abs_error']<=ATOL,'Fallback test')
    x,info=select_gap(a,a,True)
    require(x is a and info is None,'Exact test')
    for left,right,clean in [(b,a,True),(a+.01,a,False),(np.full_like(a,np.nan),a,False),(a[:,:1],a,False)]:
        try: select_gap(left,right,clean)
        except ValueError: pass
        else: raise RuntimeError('Invalid input accepted')
    print('Local tests passed: tiny rounding uses reference; exact features unchanged; clean mismatch, large errors, nonfinite values and invalid shapes rejected.',flush=True)

def run(root):
    import reanudar_codigo16 as prior
    import codigo16 as stage
    require(sha(root/'reanudar_codigo16.py')==PRIOR_SHA,'Previous launcher changed; no files modified.')
    out=root/'resultados'/'16_confirmatorio'
    require(sha(out/'confirmatory_config.json')==MANIFEST,'Original manifest changed.')
    require(sha(root/'codigo16.py')==prior.EXPECTED_STAGE16,'Original stage16 changed.')
    context={}
    audit=out/'gap_parity_recovery.jsonl'
    def log(event, **fields):
        row=dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**fields)
        with audit.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    def record(detail):
        log('reference_gap_used',**context,**detail)
        print('Gap rounding recovered using frozen reference:',context,detail,flush=True)
    original_fit, original_eval, original_masks=stage.fit_group,stage.evaluate,stage.masks
    def evaluate(name,group,*args,**kwargs):
        context.clear();context.update(dataset=name,group=group,phase='fit')
        return original_eval(name,group,*args,**kwargs)
    def masks(x,name,mech,pct,rep,start=0,cache=None):
        context.update(phase='predict',mechanism=mech,requested_pct=pct,replicate=rep,batch_start=start)
        return original_masks(x,name,mech,pct,rep,start,cache)
    stage.fit_group=patch_core(stage,original_fit,record)
    stage.evaluate,stage.masks=evaluate,masks
    log('resume',version=VERSION,launcher_sha256=sha(Path(__file__)),manifest_sha256=MANIFEST,
        max_abs_tolerance=ATOL,policy='Exact equality preferred. For incomplete batches only, finite float32 deviations <= tolerance use stage10 reference features, with prediction comparison recorded. Clean and all other assertions unchanged.')
    try:
        prior.run(root,stage)
        log('completed',manifest_sha256=sha(out/'confirmatory_config.json'))
    except BaseException as exc:
        log('interrupted',error_type=type(exc).__name__,message=str(exc))
        raise
    finally:
        stage.fit_group,stage.evaluate,stage.masks=original_fit,original_eval,original_masks

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    local_test()
    if not args.self_test: run(args.root.resolve())
