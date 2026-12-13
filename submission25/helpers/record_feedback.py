"""Associate the reported score with the exact retained model23 archive."""
from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone

root = Path(__file__).resolve().parents[2]
p = root / 'runs/public_results.json'
d = json.loads(p.read_text())
digest = hashlib.sha256((root / 'submission7.zip').read_bytes()).hexdigest()
assert digest == '2a5733eed4a22a7586b01de827fb29c5ff158eb626ee90ea096bee44d0cc9805'
entry = dict(archive='submission7.zip', version='submission23', sha256=digest,
             public_score=.65534, source='User-reported 2026-10-24: last submission',
             archive_identification='Latest retained submission7.zip is experiment23; inferred from project status',
             archive_retained=True, local_audit=.6808846098685706)
d['scored_candidates']['submission23'] = entry
d['unscored_candidates'].pop('submission23', None)
d['submission23'] = .65534
d['current_submission7_zip']['public_score'] = .65534
d['known_public_best'] = dict(version='submission23', score=.65534, archive='submission7.zip', sha256=digest)
d['archive_note'] = 'submission7.zip/model23 is best confirmed at0.65534. Model14 scored0.65510. Retain both archives.'
d['feedback_recorded_utc'] = datetime.now(timezone.utc).isoformat()
p.write_text(json.dumps(d, indent=2) + '\n')
print(json.dumps(entry))
