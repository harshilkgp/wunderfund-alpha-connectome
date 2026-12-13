"""Complete selection, deployment checks and packaging after TCN training."""
from pathlib import Path
import sys,os,argparse,json,time,traceback
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));RUN=ROOT/'runs/v8_tcn'


def status(phase,**extra):
    record=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    RUN.mkdir(exist_ok=True,parents=True);(RUN/'finish_status.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)


def worker_lock():
    """Prevent a resumed command from duplicating the automatic pipeline."""
    RUN.mkdir(exist_ok=True,parents=True);handle=(RUN/'finish.lock').open('a+b');handle.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        handle.close();return None
    handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid())).encode());handle.flush()
    return handle


def document(config,report,timing,manifest):
    checked=json.loads((ROOT/'submission8/verification.json').read_text())
    new=report['official']['weighted_pearson'];old=report['old_submission4']['weighted_pearson']
    ci=report['paired_sequence_bootstrap_gain_interval95'];blend=config.get('blend',config.get('stack_coef'))
    filename=Path(manifest['archive']).name;accepted='requested_filename' in manifest
    if config['name'].startswith('refit_head_'):
        adaptation='The selected temporal encoder uses original-train labels only. Its output head is globally refitted using 1,024 original fit sequences and 469 supplied-validation fitting groups `%4==0`, with a ridge correction to the original head. Background sampling has inclusion-probability corrections, and original rows retain most of the fit weight. The correction folds into existing head/skip matrices, adding no inference work. No selection or odd audit groups fit it; masks never enter prediction features.'
    elif config['name'].startswith('adapt_'):
        adaptation='The selected network also receives gentle full-backbone fine-tuning on 469 supplied-validation groups `%4==0`, with two candidate passes at learning rate 2e-5. The selected adaptation checkpoint is '+config['name']+'. The mask weights its training loss, with a 0.1 loss floor on unmasked rows; it is never an input. These 469 groups are excluded from selection and audit.'
    else:
        adaptation='The selected network uses original-train labels only. Disjoint supplied-data fine-tuning and a global head correction were also compared, but did not win the frozen selection.'
    text=f'''# New backbone after submission7 scored 0.65298

The previous submission's user-reported public score is **0.65298**. The new
candidate is `{filename}` ({manifest['bytes']:,} bytes), SHA-256
`{manifest['sha256']}`. Its public score is unknown: **a score above 0.6650 is not
verified**. Hidden-test improvement cannot be inferred with certainty from local
validation, particularly after repeated development on the supplied data.

## Actual changes

A new six-block, 48-channel gated causal dilated convolutional network is trained
from scratch. It uses no organizer backbone weights, hidden states, or teacher
predictions. Inputs are the current 112 values, deviations from causal EMAs of
span 16 and 256, and eight missing indicators. Convolution dilations are 1, 4, 16,
64, 256 and 1024. Current-row LayerNorm does not use future timesteps.

The new backbone trains for two full passes over 9,546 original training sequences,
with all 20,000 context rows and supervision after the 99-row warmup. Gradients
cover the complete sequence. Targets are clipped to [-2,2], and the loss is mean
absolute-target-weighted squared error, without per-sequence weight normalization.
AdamW, gradient clipping, dropout and moving-average weights are used. A parameter
average of late original-train checkpoints is another candidate, with the same
single-network inference cost. Checkpoints
preserve completed sequence/pass pairs, optimizer state and random-number state.

A fixed seed (82101) reserves 1,061 independent original-train sequences before
new-model fitting or input normalization. Input statistics use 128 fit sequences
only. {adaptation} The old
historical GRU, if selected, previously trained on all original-train sequences;
the extra original-train holdout therefore tests only the **new component**.

The selected family is **{config['family']}**, checkpoint **{config['name']}**.
The forecast-combination coefficients are {blend}. Stacked coefficients use columns
`old_t0, old_t1, new_t0, new_t1`. The optional historical component is submission4,
not submission7's residual trees. Fixed prediction means, standard deviations,
blend and mild output calibration are learned only on the selection split. Joint
four-forecast coefficients use two-fold predictions within that split for model
selection, then refit on the complete selection split before the audit. These
are constants at inference, not whole-sequence or whole-test statistics.

## Frozen validation comparison

468 complete supplied-validation groups `%4==2` select checkpoint, family and
calibration. Choices are written to `frozen_selection.json` before scoring all
936 odd audit groups. All scores pool moments globally per target, then average
the two correlations. Selection requires each target's every-20th-event score to
match or exceed the fixed submission4 reference. The alternate audit is evaluated
only after settings freeze.

| Same-sequence audit | submission4 | previous submission7 | new candidate |
|---|---:|---:|---:|
| Official mask, 936 sequences | {old:.9f} | {report['old_submission7']['weighted_pearson']:.9f} | {new:.9f} |
| Every-20th event | {report['old_submission4_every20']['weighted_pearson']:.9f} | {report['old_submission7_every20']['weighted_pearson']:.9f} | {report['every20']['weighted_pearson']:.9f} |

The official gain is {report['audit_gain_vs_submission4']:.9f}. Paired resampling
of complete audit sequences (2,000 replicates) gives a 95% interval of
[{ci[0]:.9f}, {ci[1]:.9f}]. This describes variation within these supplied audit
sequences; it does not cover leaderboard distribution shift or prior reuse of
the validation set. Full per-target results, original-train holdout diagnostics
and settings are in `runs/v8_tcn/audit_report.json` and `frozen_selection.json`.

## Runtime and archive checks

The deployed callback passed 80,000 row-by-row comparisons, 20,000 isolated
archive comparisons, warmup/reset determinism, finite float32 output, archive
integrity and Python 3.11 syntax checks. The new backbone separately passed
chunked/full equivalence and future-input perturbation checks, including causal
input features. The optional optimized legacy component is compared against
independent cached GRU rollouts and its earlier streaming implementation.

The ZIP contains only inference Python and weights. Runtime needs NumPy, Numba,
SciPy's BLAS support and threadpoolctl; Torch and downloads are unnecessary.

Paired local Windows timing uses one logical CPU and one BLAS thread. Median
callback time is {timing['median_us']['selected']:.3f} us/row versus
{timing['median_us']['previous_submission7']:.3f} for the prior submission7.
The new/previous ratio is {timing['ratio_to_previous_submission7']:.4f}. The local
39.4-million-row callback-only projection is
{timing['projected_callback_minutes_39400000_rows']:.2f} minutes. Startup, data
loading, scorer overhead and the actual Linux server hardware remain unmeasured.
The prior submission completed platform scoring, but this does not certify the
new candidate's server runtime.

The pipeline's local-evidence gate is {manifest['locally_promising']}; its local
runtime screen is {manifest['local_runtime_screen_passed']}. These gates require
positive official and alternate-moment gains over prior candidates, a positive
bootstrap lower bound over submission4,
and either a callback projection under 55 minutes or a material runtime reduction
against the previously accepted submission. They do not certify 0.6650 publicly.

## Reproduction and resumption

The supplied `docs/quick_start.md` and current official
[FAQ](https://wundernn.io/connectome/docs/faq),
[data overview](https://wundernn.io/connectome/docs/data_overview) and
[submission guide](https://wundernn.io/connectome/docs/submission_guide) were checked.

```powershell
Start-Process -FilePath (Resolve-Path venv/Scripts/python.exe).Path -ArgumentList @('-u','submission8/helpers/late_average.py') -WorkingDirectory (Get-Location).Path -WindowStyle Hidden
venv/Scripts/python.exe -u submission8/helpers/train.py --epochs 2 --threads 8 --screen-every 1024
venv/Scripts/python.exe -u submission8/helpers/finish.py
```

Training resumes automatically and skips completed sequence/pass pairs. Do not
run two trainers or late-average watchers against the same checkpoint. The
completion pipeline prevents duplicate workers with an operating-system lock.
`finish.py --watch` waits for both
passes, then launches the current selection/export code in a fresh process. All
progress, settings, predictions, weighted moments and checks remain under
`runs/v8_tcn`. No submission is uploaded automatically.
'''
    if accepted:text+='\nThe requested `submission7.zip` is an identical copy of this new archive. The old\n0.65298 archive is preserved as `submission7_0.65298.zip`.\n'
    (ROOT/'SUBMISSION8_WORKLOG.md').write_text(text,encoding='utf-8')
    if accepted:
        old_log=ROOT/'SUBMISSION7_WORKLOG.md'
        if old_log.exists():
            historical=old_log.read_text(encoding='utf-8')
            note='The old 0.65298 archive is preserved as `submission7_0.65298.zip`; the requested `submission7.zip` now contains the new backbone candidate.\n\n'
            if note not in historical:
                historical=historical.replace('`submission7.zip`','`submission7_0.65298.zip`',1)
                title,rest=historical.split('\n',1);old_log.write_text(title+'\n\n'+note+rest,encoding='utf-8')
        readme=(ROOT/'README.md').read_text(encoding='utf-8')
        readme=readme.replace('## Latest candidate: submission7, 2026-10-20','## Previous candidate: submission7, 2026-10-20')
        readme=readme.replace('Upload [submission7.zip](submission7.zip). It combines','Previous archive: [submission7_0.65298.zip](submission7_0.65298.zip). It combines')
        if '## Latest candidate: new TCN' not in readme:
            title,rest=readme.split('\n',1)
            entry=f'''

## Latest candidate: new TCN, 2026-10-21

The requested [submission7.zip](submission7.zip) now contains the new backbone
candidate; [submission8.zip](submission8.zip) is an identical copy. The prior
0.65298 archive is [preserved separately](submission7_0.65298.zip).

The new model trains a causal temporal network from scratch. On the same 936
audit sequences, submission4 scores {old:.6f} and the new candidate scores
{new:.6f}. Its public score is unknown; **0.6650 is not verified**. See the
[new worklog](SUBMISSION8_WORKLOG.md) for splits, uncertainty, runtime and checks.
'''
            (ROOT/'README.md').write_text(title+entry+rest,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    if args.watch:
        if not (RUN/'epoch_2.pt').exists():status('waiting_for_training')
        while not (RUN/'epoch_2.pt').exists():time.sleep(20)
        import subprocess
        subprocess.run([sys.executable,'-u',str(Path(__file__).resolve())],cwd=str(ROOT),check=True);return
    if not (RUN/'epoch_2.pt').exists():raise ValueError('Two full training passes must finish first')
    guard=worker_lock()
    if guard is None:print('The completion pipeline is already running.',flush=True);return
    log=(RUN/'finish.log').open('a',encoding='utf-8',buffering=1);sys.stdout=log;sys.stderr=log
    try:
        for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='4'
        os.environ['OPENBLAS_NUM_THREADS']='1'
        import numpy as np,torch
        from threadpoolctl import threadpool_limits
        from submission8.helpers import evaluate,joint,deploy
        from submission8.helpers.data import normalizer
        torch.set_num_threads(4);torch.set_num_interop_threads(1);threadpool_limits(1,user_api='blas')
        np.finfo(np.float32);np.finfo(np.float64);torch.set_flush_denormal(True)
        # Fresh fitting processes release large Parquet metadata and backward
        # workspaces before the next phase on this RAM-constrained machine.
        import subprocess
        child_flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        status('disjoint_full_backbone_finetuning')
        subprocess.run([sys.executable,'-u',str(ROOT/'submission8/helpers/adapt.py')],cwd=str(ROOT),stdout=log,stderr=log,check=True,creationflags=child_flags)
        status('global_new_network_head_fit')
        subprocess.run([sys.executable,'-u',str(ROOT/'submission8/helpers/refit_head.py')],cwd=str(ROOT),stdout=log,stderr=log,check=True,creationflags=child_flags)
        states=evaluate.candidate_states();norm=normalizer();groups=np.arange(2,1873,4)
        status('standalone_selection');pure=evaluate.select(states,norm,groups)
        status('complementary_model_selection');config=joint.select(states,norm,pure,groups)
        status('frozen_audit',candidate=config['name'],family=config['family'])
        state=states[config['name']];report=joint.audit(state,norm,config,np.arange(1,1873,2))
        status('export_and_backbone_verification');stage,files,checked=deploy.export(config,state,norm)
        status('deployed_streaming_verification');checked,x=deploy.verify(stage,state,norm,config,checked)
        status('paired_runtime');timing=deploy.benchmark(stage,x)
        status('package_and_isolate');manifest=deploy.package(stage,files,checked,timing,config,report,x)
        status('document');document(config,report,timing,manifest)
        status('complete',**manifest)
    except Exception as error:
        status('failed',error=str(error));traceback.print_exc();raise


if __name__=='__main__':main()
