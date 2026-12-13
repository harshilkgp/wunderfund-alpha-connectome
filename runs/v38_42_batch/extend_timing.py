"""Extend every unchanged payload from three to nine pairs, retaining all samples."""
from common import *
from deploy import load_native
from types import SimpleNamespace
import psutil, shutil

setup(1)
torch.set_flush_denormal(False)
process = psutil.Process()
process.cpu_affinity([0 if 0 in process.cpu_affinity() else process.cpu_affinity()[0]])
with np.load(RUN / '41_isolation_inputs.npz') as z:
    x = z['x']
history = RUN / 'timing_before_extension'
history.mkdir(exist_ok=True)
begin = time.perf_counter()
control = load_native(ROOT / 'submission26', 'extended_control')
for j, row in enumerate(x[:100]):
    control.predict(SimpleNamespace(seq_ix=910000, step_in_seq=j, need_prediction=j >= 99, state=row))
event('extended_timing_control_ready', seconds=round(time.perf_counter() - begin, 1))
combined = {}
for family in FAMILIES:
    path = RUN / f'{family}_runtime.json'
    old = json.loads(path.read_text())
    if old.get('paired_trials') == 9:
        combined[family] = old
        continue
    backup = history / path.name
    if not backup.exists():
        shutil.copy2(path, backup)
    stage = ROOT / ('submission' + family)
    manifest = json.loads((RUN / f'{family}_runtime_manifest.json').read_text())
    for name, digest in manifest['hashes'].items():
        assert hashlib.sha256((stage / name).read_bytes()).hexdigest() == digest
    begin = time.perf_counter()
    net = load_native(stage, 'extended_' + family)
    for j, row in enumerate(x[:100]):
        net.predict(SimpleNamespace(seq_ix=910001, step_in_seq=j, need_prediction=j >= 99, state=row))
    cold = time.perf_counter() - begin
    event('extended_timing_candidate_ready', candidate='submission' + family, seconds=round(cold, 1))
    nets = dict(selected=net, public26=control)
    for name, value in nets.items():
        for j, row in enumerate(x):
            value.predict(SimpleNamespace(seq_ix=910002, step_in_seq=j, need_prediction=j >= 99, state=row))
    timing = {k: list(v) for k, v in old['microseconds_per_row'].items()}
    for repeat in range(6):
        for name in (('selected', 'public26') if repeat % 2 else ('public26', 'selected')):
            begin = time.perf_counter()
            for j, row in enumerate(x):
                nets[name].predict(SimpleNamespace(seq_ix=910010 + repeat, step_in_seq=j, need_prediction=j >= 99, state=row))
            timing[name].append((time.perf_counter() - begin) / len(x) * 1e6)
    med = {k: float(np.median(v)) for k, v in timing.items()}
    paired = np.array(timing['selected']) / np.array(timing['public26'])
    ratio = max(med['selected'] / med['public26'], float(np.quantile(paired, .75)))
    cold = max(cold, old['cold_seconds'])
    normalized = old['historical_conservative_parent_callback_minutes'] * ratio + cold / 60
    report = dict(old, microseconds_per_row=timing, median_us=med, paired_ratios=paired.tolist(),
        conservative_ratio_to_confirmed26=ratio, cold_seconds=cold, control_normalized_minutes=normalized,
        raw_current_host_minutes=med['selected'] * 39.4 / 60 + cold / 60,
        local_runtime_screen_passed=bool(ratio <= 1. and normalized < 58.5), paired_trials=9,
        protocol_extension='All five unchanged payloads extended from3to9pairs because3pairs were noisy. All original samples retained; thresholds unchanged. Fresh full-sequence warm-up before additional pairs. Startup uses the worse measured cold time.')
    write(path, report)
    combined[family] = report
    event('extended_runtime_result', candidate='submission' + family,
        ratio=ratio, minutes=normalized, passed=report['local_runtime_screen_passed'], paired_ratios=paired.tolist())
write(RUN / 'runtime_compare.json', combined)
