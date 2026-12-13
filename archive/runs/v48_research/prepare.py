"""Reuse full fit-only caches without re-extracting the frozen encoders."""
from common import *
from submission25.helpers.core import packed_cache


def initialize():
    assert hashlib.sha256((ROOT / 'submission42.zip').read_bytes()).hexdigest() == PARENT_SHA
    plan = dict(
        output='Exactly one new ZIP after all selection, audit and runtime checks',
        reference='submission42.zip', reference_sha256=PARENT_SHA, public_reference=.65572,
        hypotheses=['Four times more original training samples at unchanged aggregate source weight',
            'Larger nonlinear teacher trained only on fitting labels, distilled into the same 64-unit deployment head',
            'Re-estimate shallow corrections for the newly learned representation'],
        fitting='All 128 cached rows from each of 9546 original fitting sequences; 429154 dense scored rows from 469 valid fitting groups (group modulo4==0)',
        source_weight='Original .0625 times the existing bounded propensity weight; dense valid rows weight1',
        teacher=dict(epochs=12, width=[256,128], dropout=.15, lr=.0003, anchor=.2),
        direct_student=dict(epochs=12, width=64, dropout=.1, lr=.0001, anchor=.2),
        distillation=dict(epochs=8, teacher_weight=.8, supervised_weight=.2),
        selection='468 valid groups modulo4==2; compare complete checkpoints and fixed interpolation factors .25/.5/1; one complete model then shallow correction selected on these groups only',
        selection_diagnostics='Require official gain>0 and every20 gain>=-.0002; prefer smaller update within .00002 of the best eligible mean',
        audit='936 odd validation groups evaluated once after final freeze; no audit retuning. Paired sequence bootstrap; positive gain with positive 95% lower bound required to claim local improvement',
        additional_audit='Original1061-sequence unmasked holdout, inherited backbone label exposure disclosed',
        failure_policy='If no candidate establishes improvement or meets runtime, retain confirmed42 as the sole selected submission and report honestly',
        runtime='One logical CPU, one BLAS thread, nine alternating pairs versus confirmed42; conservative max(median ratio,paired75th percentile); historical callback estimate plus fresh startup below58.5minutes; raw host timings reported',
        verification='Independent float32 reference on80kfull-context rows, warmup/finite/reset/skippedoutputs/causality, Python3.11syntax, CRC, size, fresh isolated process',
        limitations='Historically reused validation and inherited original holdout exposure; public and Linux runtime unverified',
        external_market_data=False, inference_targets_or_scoring_mask=False)
    path=RUN/'plan.json'
    if path.exists():
        assert json.loads(path.read_text())==plan
    else:
        write(path,plan)
    (ROOT/'runs/ACTIVE_EXPERIMENTS.md').write_text('# One final submission in progress\n\nResearch and expanded fitting in runs/v48_research/. Only one new ZIP will be created after selection and verification. Confirmed public reference: submission42.zip at0.65572. Existing archives are preserved. See plan.json and status.json.\n',encoding='utf-8')


def prepare():
    CACHE.mkdir(exist_ok=True)
    if (CACHE/'complete.json').exists():
        event('expanded_cache_already_complete', **json.loads((CACHE/'complete.json').read_text()))
        return
    plan=json.loads((ROOT/'runs/v21_quadratic/cache_plan.json').read_text())
    n_original=plan['original_fit_rows']
    dense_start=json.loads((OLD_CACHE/'complete.json').read_text())['original_rows']
    old={k:np.load(OLD_CACHE/f'{k}.npy',mmap_mode='r') for k in ('q','base','linear','y','source')}
    n=n_original+len(old['q'])-dense_start
    specs={'q':((n,922),np.int16),'y':((n,2),np.float32),'source':((n,),np.float32),
        'reference':((n,2),np.float32),'fixed':((n,2),np.float32)}
    arrays={k:np.load(CACHE/f'{k}.npy',mmap_mode='r+') if (CACHE/f'{k}.npy').exists()
        else np.lib.format.open_memmap(CACHE/f'{k}.npy',mode='w+',shape=shape,dtype=dt)
        for k,(shape,dt) in specs.items()}
    startrow=json.loads((CACHE/'progress.json').read_text())['rows'] if (CACHE/'progress.json').exists() else 0
    yy=np.load(ROOT/'runs/v21_quadratic/train_cache/y.npy',mmap_mode='r')
    ww=np.load(ROOT/'runs/v21_quadratic/focused_weights.npy',mmap_mode='r')
    mean,std,coef=fixed()
    forecast=RootForecast()
    start=time.perf_counter()
    for a in range(startrow,n,8192):
        b=min(a+8192,n)
        if a<n_original:
            end=min(b,n_original)
            ix=np.arange(a,end)
            f=packed_cache(ix)
            z=np.clip((f-mean)/std,-8,8)
            d=dict(q=np.rint(z*128).astype(np.int16),base=f[:,-2:],linear=(z@coef[:,:922].T+coef[:,922]).astype(np.float32))
            y=np.array(yy[a:end]);source=.0625*np.array(ww[a:end])
            if end<b:
                z0=dense_start;z1=z0+b-end
                d={k:np.concatenate((d[k],np.array(old[k][z0:z1]))) for k in d}
                y=np.concatenate((y,np.array(old['y'][z0:z1])))
                source=np.concatenate((source,np.ones(b-end,np.float32)))
        else:
            z0=dense_start+a-n_original;z1=z0+b-a
            d={k:np.array(old[k][z0:z1]) for k in ('q','base','linear')}
            y=np.array(old['y'][z0:z1]);source=np.ones(b-a,np.float32)
        base,ref=fixed_and_reference(d,forecast)
        values=dict(q=d['q'],y=y,source=source,fixed=base,reference=ref)
        for k,v in values.items():
            assert np.isfinite(v).all()
            arrays[k][a:b]=v
        if b==n or ((a-startrow)//8192+1)%16==0:
            for v in arrays.values():v.flush()
            write(CACHE/'progress.json',dict(rows=b,total=n))
            event('expanded_fit_cache',rows=b,total=n,seconds=round(time.perf_counter()-start,1))
            close(arrays)
            arrays={k:np.load(CACHE/f'{k}.npy',mmap_mode='r+') for k in specs}
    close(arrays)
    check={k:np.load(CACHE/f'{k}.npy',mmap_mode='r') for k in ('q','y','source','reference')}
    # The old 32-row-per-sequence subset must be an exact subset of the new cache.
    old_ix=np.arange(0,n_original,4,dtype=np.int64)
    for a in range(0,len(old_ix),8192):
        ix=old_ix[a:a+8192]
        np.testing.assert_array_equal(check['q'][ix],old['q'][a:a+len(ix)])
        np.testing.assert_array_equal(check['y'][ix],old['y'][a:a+len(ix)])
        np.testing.assert_array_equal(check['source'][ix]*4,old['source'][a:a+len(ix)])
    np.testing.assert_array_equal(check['y'][n_original:],old['y'][dense_start:])
    with np.load(ROOT/'submission42/neural_weights.npz') as actual:
        np.testing.assert_array_equal(actual['mean'],mean)
        np.testing.assert_array_equal(actual['std'],std)
    close(check);close(old);close({'y':yy,'w':ww})
    value=dict(rows=n,original_rows=n_original,dense_valid_rows=n-n_original,
        original_fitting_sequences=9546,valid_fitting_sequences=469,new_selection_or_audit_labels=False,
        original_source_multiplier=.0625,prior_original_rows=305472)
    write(CACHE/'complete.json',value)
    event('expanded_fit_cache_complete',**value)


if __name__=='__main__':
    setup(4)
    initialize()
    prepare()
