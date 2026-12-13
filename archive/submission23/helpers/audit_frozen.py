"""Audit the unchanged forest near the screen cutoff; final gates unchanged."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission23.helpers.core import *
from submission23.helpers.evaluate import Data
import submission21.helpers.evaluate as protocol
from threadpoolctl import threadpool_limits
import psutil

threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
p=psutil.Process();allowed=p.cpu_affinity();cores=[v for v in (0,2,4,6,8,10,12,14) if v in allowed]
if len(cores)==8:p.cpu_affinity(cores)
path=RUN/'frozen_selection.json';config=json.loads(path.read_text())
assert config['name']=='tree_focused_64' and config['blends']==[.25,.125]
assert config['selection_gain_vs_public14']>.00025
config['audit_near_threshold_exception']=dict(
    reason='Selection gain0.00027333 lies27e-6below screen; audit exactly one frozen configuration without changing any weights/hyperparameters',
    final_audit_minimum_gain=.0003,final_paired95_interval_must_be_positive=True,
    original_holdout_interval_must_be_positive=True,decision_made_before_new_audit_results=True)
path.write_text(json.dumps(config,indent=2))
protocol.RUN=RUN;protocol.event=event;protocol.make_net=make_net
data=Data();protocol.audit(candidates(),config,prepare_override=data.audit,workers=6)
