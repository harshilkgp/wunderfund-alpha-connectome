from pathlib import Path
import hashlib,json
from datetime import datetime,timezone

root=Path(__file__).resolve().parents[2]
archive=root/'submission26.zip'
sha=hashlib.sha256(archive.read_bytes()).hexdigest()
assert sha=='81c9a5c5269256d3e838df57e4f4f7004f896a721284a13875129b28ce037c55'
path=root/'runs/public_results.json';d=json.loads(path.read_text())
entry=dict(version='submission26',archive=archive.name,sha256=sha,public_score=.65548,
           source='User-reported 2026-10-24 after the latest submission26',archive_retained=True,
           local_audit=.6812283118384602)
d['scored_candidates']['submission26']=entry
d['unscored_candidates'].pop('submission26',None)
d['submission26']=.65548
d['known_public_best']=dict(version='submission26',score=.65548,archive=archive.name,sha256=sha)
if d.get('latest_candidate',{}).get('version')=='submission26':d['latest_candidate']['public_score']=.65548
d['feedback_recorded_utc']=datetime.now(timezone.utc).isoformat()
d['archive_note']='submission26.zip is best confirmed at0.65548; retain submission7.zip/model23 at0.65534 and submission14.zip at0.65510.'
path.write_text(json.dumps(d,indent=2)+'\n')
print(json.dumps(entry))
