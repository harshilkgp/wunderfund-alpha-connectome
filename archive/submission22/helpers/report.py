"""Persist the research result and the exact currently recommended artifact."""
from pathlib import Path
import datetime,json

ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v22_state_residual'
outcome=json.loads((RUN/'final_outcome.json').read_text())
config=json.loads((RUN/'frozen_selection.json').read_text())
path=RUN/'audit_report.json';audit=json.loads(path.read_text()) if path.exists() else None
passed=outcome.get('quality_gate_passed',False) and outcome.get('local_runtime_screen_passed',False)
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
with (ROOT/'SUBMISSION21_WORKLOG.md').open('a',encoding='utf-8') as f:
    f.write('\n\nFinal result, '+now+':\n\n```json\n'+json.dumps(outcome,indent=2)+'\n```\n')
    f.write('\nFrozen selection: '+config['name']+'; mean '+str(config['selection_score'])+
            '; gain vs public14 '+str(config['selection_gain_vs_public14'])+'.\n')
    if audit:f.write('\nAudit:\n\n```json\n'+json.dumps(audit,indent=2)+'\n```\n')
path=ROOT/'runs/public_results.json';d=json.loads(path.read_text())
d.setdefault('latest_experiments',{})['submission22']=dict(
    quality_gate_passed=outcome.get('quality_gate_passed',False),
    local_runtime_screen_passed=outcome.get('local_runtime_screen_passed'),
    outcome_file='runs/v22_state_residual/final_outcome.json')
if passed:
    d['unscored_candidates']['submission22']=dict(archive='submission22.zip',sha256=outcome['sha256'],public_score=None,
        local_audit=audit['official']['weighted_pearson'],quality_gate_passed=True,local_runtime_screen_passed=True)
    d['current_submission7_zip']=dict(version='submission22',sha256=outcome['sha256'],public_score=None,
        local_audit=audit['official']['weighted_pearson'],local_every20=audit['every20']['weighted_pearson'],
        known_public_baseline=.65510,known_public_baseline_archive='submission14_0.65510.zip',requested_public_score_verified=False)
    d['archive_note']='Public best remains14=0.65510;20scored0.65508. New7=21is unscored; public0.67not achieved.'
d['artifact_updated_utc']=now;path.write_text(json.dumps(d,indent=2)+'\n')
readme=ROOT/'README.md';s=readme.read_text(encoding='utf-8');marker='## Previous candidate: recurrent model9'
history=s[s.index(marker):] if marker in s else s
if passed:
    text=('# Alfa Connectome: ML competition by Wunder Fund\n\n'
          '## Current candidate, 2026-10-23\n\n'
          '[submission7.zip](submission7.zip) is identical to [submission22.zip](submission22.zip). '
          'It adds a broadly trained '+('linear' if config['family']=='linear' else 'rank-16 neural')+' residual to the exact public14 model. '
          'The new head covers all 9,546 original fit sequences.\n\n'
          'Frozen local validation audit: **'+format(audit['official']['weighted_pearson'],'.9f')+
          '**; every20: '+format(audit['every20']['weighted_pearson'],'.9f')+
          '; original-holdout gain: '+format(audit['original_holdout_gain'],'.9f')+'. '
          'These are local results. The public best remains **submission14 at0.65510**; '
          'model20 scored **0.65508**. Model21 is unscored and public0.67has not been achieved.\n\n'
          'One-CPU conservative callback-plus-startup estimate: '+format(json.loads((RUN/'runtime_serial.json').read_text())['conservative_callback_plus_startup_minutes'],'.2f')+
          'minutes.80,000independent streaming rows, reset/causality, CRC and fresh isolated ZIP checks passed. '
          'Actual Linux scorer runtime remains unmeasured.\n\n'
          'SHA256: `'+outcome['sha256']+'`. See [model21 worklog](SUBMISSION21_WORKLOG.md).\n\n')
else:
    text=('# Alfa Connectome: ML competition by Wunder Fund\n\n'
          '## Current recommendation, 2026-10-23\n\n'
          'Use **[submission14.zip](submission14.zip)**, the user-reported public best at **0.65510**. '
          '[submission20.zip](submission20.zip), also currently stored in submission7.zip, scored **0.65508**.\n\n'
          'The broader recurrent-state residual experiment22 finished, but did not pass all quality/runtime gates. '
          'No new candidate is recommended. See [model21 worklog](SUBMISSION21_WORKLOG.md). '
          'The requested public0.67has not been achieved.\n\n')
readme.write_text(text+history,encoding='utf-8')
p=ROOT/'runs/ACTIVE_EXPERIMENTS.md';old=p.read_text(encoding='utf-8')
p.write_text('COMPLETED2026-10-23: broad-data experiment21 finished. '
             +('New7=21, public score unknown. ' if passed else 'Retain public14=0.65510; no new recommended ZIP. ')
             +'See runs/v22_state_residual/final_outcome.json. No experiment workers remain.\n\n'+old,encoding='utf-8')
print(json.dumps(dict(complete=True,recommended='submission22.zip' if passed else 'submission14.zip',public_best=.65510,public_target_achieved=False)))
