"""Record the verified candidate and preserve exact public-scored baselines."""
from pathlib import Path
import datetime,hashlib,json,shutil,zipfile

ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v23_shallow_residual'
outcome=json.loads((RUN/'final_outcome.json').read_text())
audit=json.loads((RUN/'audit_report.json').read_text())
config=json.loads((RUN/'frozen_selection.json').read_text())
alternative=json.loads((ROOT/'runs/v24_moment_ratio/final_outcome.json').read_text())
alternative_config=json.loads((ROOT/'runs/v24_moment_ratio/frozen_selection.json').read_text())
passed=outcome.get('quality_gate_passed',False) and outcome.get('local_runtime_screen_passed',False)
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
expected14='5f47f7f5d3de1973aef4822605afa2deaafd22f17590c5456690e4d6af014414'
expected20='f996fb335b75510c57d3d012ed717d647e1296adcb01a0f7a91ac2391e46d2cc'
for name,expected in [('submission14.zip',expected14),('submission14_0.65510.zip',expected14),
                      ('submission20.zip',expected20),('submission20_0.65508.zip',expected20)]:
    if (ROOT/name).exists():assert digest(ROOT/name)==expected,name
    else:assert name!='submission14.zip',name
if passed:
    archive=ROOT/'submission23.zip'
    if not archive.exists():archive=ROOT/'submission7.zip'
    assert digest(archive)==outcome['sha256']
    assert outcome['standalone_verification']['bit_exact'] and outcome['zip_crc']=='passed'
    assert config['selection_score']>=alternative_config['selection_score'] or not alternative['quality_gate_passed']
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    assert digest(ROOT/'submission7.zip') in (expected20,outcome['sha256'])
    if archive.name!='submission7.zip':shutil.copy2(archive,ROOT/'submission7.zip')
    assert digest(ROOT/'submission7.zip')==outcome['sha256']
    outcome['selected_archive']=str(ROOT/'submission7.zip');outcome['promoted_utc']=now
    (RUN/'final_outcome.json').write_text(json.dumps(outcome,indent=2)+'\n')

path=ROOT/'runs/public_results.json';d=json.loads(path.read_text())
for name,folder,result in [('submission23','v23_shallow_residual',outcome),('submission24','v24_moment_ratio',alternative)]:
    d.setdefault('latest_experiments',{})[name]=dict(quality_gate_passed=result.get('quality_gate_passed',False),
        local_runtime_screen_passed=result.get('local_runtime_screen_passed'),outcome_file=f'runs/{folder}/final_outcome.json')
if passed:
    d['unscored_candidates']['submission23']=dict(archive='submission7.zip',sha256=outcome['sha256'],public_score=None,
        local_audit=audit['official']['weighted_pearson'],quality_gate_passed=True,local_runtime_screen_passed=True)
    d['current_submission7_zip']=dict(version='submission23',sha256=outcome['sha256'],public_score=None,
        local_audit=audit['official']['weighted_pearson'],local_every20=audit['every20']['weighted_pearson'],
        known_public_baseline=.65510,known_public_baseline_archive='submission14.zip',requested_public_score_verified=False)
    d['archive_note']='Public best remains submission14 at0.65510. The unscored model23 is saved as submission7.zip. Duplicate and superseded ZIPs were removed at user request; public0.67 remains unverified.'
d['artifact_updated_utc']=now;path.write_text(json.dumps(d,indent=2)+'\n')

timing=json.loads((RUN/'runtime_serial.json').read_text())
readme=ROOT/'README.md';s=readme.read_text(encoding='utf-8');marker='## Data'
history=s[s.index(marker):] if marker in s else ''
if passed:
    intro=('# Alfa Connectome: ML competition by Wunder Fund\n\n'
           '## New candidate, 2026-10-23\n\n'
           'Submit **[submission7.zip](submission7.zip)** for experiment23. The model adds a focused analytic '
           'linear correction and two shallow tree ensembles to the exact public14 model, using its existing causal states.\n\n'
           'The frozen local audit is **'+format(audit['official']['weighted_pearson'],'.9f')+
           '** versus public14\'s '+format(audit['public14']['weighted_pearson'],'.9f')+
           ', a gain of '+format(audit['gain_vs_public14'][0],'.9f')+'. '
           'The original-data holdout gain is '+format(audit['original_holdout_gain'],'.9f')+'. '
           'These are local comparisons; **the new public score is unknown and 0.67 is unverified**. '
           'The confirmed public best remains [submission14.zip](submission14.zip) at **0.65510**; '
           'model20 scored 0.65508. Older and duplicate ZIPs were removed at user request.\n\n'
           'Verification passed 80,000 independent streaming rows, same-input LightGBM/tree-export comparisons, '
           'sequence reset and future-suffix causality, ZIP integrity, and 20,000 bit-exact rows from a fresh isolated ZIP. '
           'The conservative one-CPU callback-plus-startup estimate is '+
           format(timing['conservative_callback_plus_startup_minutes'],'.2f')+' minutes. '
           'Actual Linux scorer and I/O runtime remain unmeasured. See [worklog](SUBMISSION23_WORKLOG.md).\n\n'
           'SHA256: `'+outcome['sha256']+'`.\n\n')
else:
    intro=('# Alfa Connectome: ML competition by Wunder Fund\n\n## Current recommendation, 2026-10-23\n\n'
           'The confirmed public best remains **[submission14.zip](submission14.zip)** at **0.65510**. '
           'Model23 passed its local quality audit but failed the local runtime screen. '
           'No new candidate is promoted. Public0.67 remains unverified. See [worklog](SUBMISSION23_WORKLOG.md).\n\n')
readme.write_text(intro+history,encoding='utf-8')

worklog=ROOT/'SUBMISSION23_WORKLOG.md'
if passed:
    text=worklog.read_text(encoding='utf-8').replace('Status: binning/training. No submission23 recommendation yet.',
        'Status: complete. The verified experiment23 candidate is submission7.zip. Public score unknown.')
    worklog.write_text(text,encoding='utf-8')
with worklog.open('a',encoding='utf-8') as f:
    f.write('\n\nFinal verification, '+now+':\n\n')
    f.write('The frozen 64-tree correction uses target blends 0.25/0.125. Its selection gain was 0.000273326, '
            'and the previously documented near-threshold exception allowed exactly this frozen audit. '
            'No audit-based parameter refit was performed. The final quality gates passed.\n\n')
    f.write('| Local comparison | New23 | Public14 | Gain |\n|---|---:|---:|---:|\n')
    f.write('| Validation audit, 936 sequences | %.9f | %.9f | %.9f |\n' %
            (audit['official']['weighted_pearson'],audit['public14']['weighted_pearson'],audit['gain_vs_public14'][0]))
    f.write('| Original-data holdout, 1061 sequences | %.9f | %.9f | %.9f |\n' %
            (audit['original_holdout']['weighted_pearson'],audit['original_holdout_public14']['weighted_pearson'],audit['original_holdout_gain']))
    f.write('\nPaired 95% gain interval on the validation audit: '+str(audit['paired_bootstrap_interval95'][0])+
            '; original holdout: '+str(audit['original_holdout_interval95'])+'.\n\n')
    f.write('Limitations: '+audit['limitation']+' Local audit scores do not establish a public score. '
            'Historical supplied-validation reuse limits generalization conclusions. The new public score is unknown.\n\n')
    f.write('Model24\'s conditional moment-ratio alternative finished with selection gain '+
            format(alternative_config['selection_gain_vs_public14'],'.9f')+
            ', below the minimum 0.0003. It was rejected before auditing/deployment.\n\n')
    f.write('Runtime optimization preserved the trained parameters and predictions: the unused spectral scalar '
            'forecast is omitted, parent kernels are inlined with grouped arguments, and the trees use complete '
            'depth-four heaps with integer thresholds on the existing 1/128 input grid. Early leaves are duplicated '
            'without changing their value. Integer comparisons are exactly equivalent on this grid. '
            'All streaming and isolation checks were rerun after these changes.\n\n')
    f.write('```json\n'+json.dumps(outcome,indent=2)+'\n```\n\n')
    f.write('Reproduction: `venv\\Scripts\\python.exe submission23/helpers/deploy.py` verifies; '
            '`venv\\Scripts\\python.exe submission23/helpers/deploy.py --finish` benchmarks and packages; '
            '`venv\\Scripts\\python.exe submission23/helpers/report.py` records the recommendation.\n')
worklog24=ROOT/'SUBMISSION24_WORKLOG.md'
if worklog24.exists():
    worklog24.write_text(worklog24.read_text(encoding='utf-8').replace('Status: fitting conditional moments. No submission24 recommendation yet.',
        'Status: complete and rejected on selection; no submission24 archive created.'),encoding='utf-8')
    with worklog24.open('a',encoding='utf-8') as f:
        f.write('\n\nCompleted '+now+': selection gain '+format(alternative_config['selection_gain_vs_public14'],'.9f')+
                ' did not exceed 0.0003. No model24 archive created or recommended. Public14 remains the scored best; '
                'new23 is unscored.\n')
active=ROOT/'runs/ACTIVE_EXPERIMENTS.md'
active.write_text('COMPLETED '+now+': models21/22/24 rejected; model23 quality audit and deployment finished. '+
                 ('Experiment23 is saved as submission7.zip; public score unknown. ' if passed else 'No new recommended archive. ')+
                 'Public14 remains best0.65510;20scored0.65508. Public0.67 not verified. No experiment workers remain. '
                 'See runs/v23_shallow_residual/final_outcome.json and ../SUBMISSION23_WORKLOG.md.\n',encoding='utf-8')
print(json.dumps(dict(complete=True,recommended='submission7.zip' if passed else 'submission14.zip',public_best=.65510,
                      new_public_score=None,public_target_verified=False),indent=2))
