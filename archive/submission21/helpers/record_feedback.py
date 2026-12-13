"""Record the user-reported result without changing any scored payload."""
from pathlib import Path
import datetime, hashlib, json, shutil

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / 'runs/public_results.json'
d = json.loads(path.read_text())
digest = hashlib.sha256((ROOT / 'submission20.zip').read_bytes()).hexdigest()
assert digest == 'f996fb335b75510c57d3d012ed717d647e1296adcb01a0f7a91ac2391e46d2cc'
assert hashlib.sha256((ROOT / 'submission7.zip').read_bytes()).hexdigest() == digest
backup = ROOT / 'submission20_0.65508.zip'
if backup.exists():
    assert hashlib.sha256(backup.read_bytes()).hexdigest() == digest
else:
    shutil.copy2(ROOT / 'submission20.zip', backup)
entry = d['unscored_candidates'].pop('submission20', {})
entry.update(archive='submission20.zip', sha256=digest, public_score=0.65508,
             source='User-reported 2026-10-23 after uploading submission7/model20',
             backup=backup.name)
d['scored_candidates']['submission20'] = entry
d['submission20'] = 0.65508
d['current_submission7_zip']['public_score'] = 0.65508
d['archive_note'] = ('Public best remains submission14 at 0.65510. '
    'submission7.zip and submission20.zip are identical and scored 0.65508. '
    'The public 0.67 target has not been achieved.')
d['feedback_recorded_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path.write_text(json.dumps(d, indent=2) + '\n')
readme = ROOT / 'README.md'
s = readme.read_text(encoding='utf-8')
s = s.replace('The new public score and requested 0.67 remain unverified.',
              'Model20 was subsequently reported at **0.65508**, below model14 at **0.65510**. The requested public 0.67 has not been achieved.')
readme.write_text(s, encoding='utf-8')
with (ROOT / 'SUBMISSION20_WORKLOG.md').open('a', encoding='utf-8') as f:
    f.write('\n\nPublic feedback, 2026-10-23: the user reports **0.65508** for model20. '
            'Submission14 remains the public best at **0.65510**. '
            'The local audit increase did not transfer to a public gain. '
            'The scored model20 payload is preserved in submission20_0.65508.zip.\n')
print(json.dumps(dict(recorded=True, model20_public=.65508, public_best=.65510,
                      backup=backup.name, sha256=digest)))
