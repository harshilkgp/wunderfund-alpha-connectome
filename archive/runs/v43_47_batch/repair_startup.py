"""Remeasure startup after the documented overnight interruption; retain timings."""
from common import *
from deploy import load_native
from types import SimpleNamespace
import shutil, psutil

setup(1); threadpool_limits(1); torch.set_flush_denormal(False)
process = psutil.Process(); process.cpu_affinity([0 if 0 in process.cpu_affinity() else process.cpu_affinity()[0]])
family = '43'
stage = ROOT / 'submission43'
manifest = json.loads((RUN / '43_runtime_manifest.json').read_text())
for name, digest in manifest['hashes'].items():
    assert hashlib.sha256((stage / name).read_bytes()).hexdigest() == digest
history = RUN / 'interrupted_measurements'; history.mkdir(exist_ok=True)
for name in ('43_runtime.json', '43_stream_verification.json'):
    if not (history / name).exists():
        shutil.copy2(RUN / name, history / name)
old = json.loads((history / '43_runtime.json').read_text())
assert old['cold_seconds'] > 3600, 'Only the documented interrupted startup may be replaced'
with np.load(RUN / '43_isolation_inputs.npz') as z:
    x = z['x']
wall_begin = time.perf_counter(); cpu_begin = time.process_time()
net = load_native(stage, 'fresh_startup43')
for j, row in enumerate(x[:100]):
    p = net.predict(SimpleNamespace(seq_ix=991331, step_in_seq=j, need_prediction=j >= 99, state=row))
cold = time.perf_counter() - wall_begin; cpu = time.process_time() - cpu_begin
assert cold < max(3 * cpu, cpu + 120), ('Fresh startup was interrupted too', cold, cpu)
report = json.loads((RUN / '43_runtime.json').read_text())
report['interrupted_startup_wall_seconds'] = old['cold_seconds']
report['startup_remeasurement_reason'] = 'Original startup spans machine inactivity from2026-10-25to2026-10-26; saved proof has54135.9seconds but process consumed only minutes of CPU. Original paired callback samples retained unchanged.'
report['fresh_startup_cpu_seconds'] = cpu; report['cold_seconds'] = cold
report['control_normalized_minutes'] = report['historical42_conservative_callback_minutes'] * report['conservative_ratio_to_confirmed42'] + cold / 60
report['raw_current_host_minutes'] = report['median_us']['selected'] * 39.4 / 60 + cold / 60
report['local_runtime_screen_passed'] = bool(report['control_normalized_minutes'] < 58.5)
write(RUN / '43_runtime.json', report)
combined = json.loads((RUN / 'runtime_compare.json').read_text()); combined['43'] = report
write(RUN / 'runtime_compare.json', combined)
proof = json.loads((RUN / '43_stream_verification.json').read_text())
proof.update(cold_seconds=cold, interrupted_startup_wall_seconds=old['cold_seconds'], fresh_startup_cpu_seconds=cpu)
write(RUN / '43_stream_verification.json', proof)
event('interrupted_startup_remeasured', cold_seconds=cold, cpu_seconds=cpu,
      minutes=report['control_normalized_minutes'], passed=report['local_runtime_screen_passed'])
