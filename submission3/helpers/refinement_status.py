"""Recent processing ETA, excluding long pauses in the computer/session."""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json
from pathlib import Path
import statistics
path=Path(__file__).resolve().parents[2]/'runs/refinement_v3/training_log.jsonl'
rows=[json.loads(line) for line in path.read_text().splitlines()[-30:]]
intervals=[]
for a,b in zip(rows,rows[1:]):
    dt=b['elapsed_seconds']-a['elapsed_seconds']
    dn=b['sequences']-a['sequences']
    if 0<dt<60 and dn>0: intervals.append(dt/dn)
last=rows[-1]
seconds=statistics.median(intervals) if intervals else None
print(json.dumps({'completed_sequences':last['sequences'],'total_sequences':10607,
                  'training_target_rows':last['sequences']*19901,
                  'recent_seconds_per_sequence':seconds,
                  'estimated_training_minutes_remaining':round((10607-last['sequences'])*seconds/60,1) if seconds else None}))
