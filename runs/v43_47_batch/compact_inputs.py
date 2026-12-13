"""Drop unused feature gathering; all tree decisions and leaf values are identical."""
from common import *
import shutil, ast

stage = ROOT / 'submission44'
metadata_path = stage / 'MODEL.json'
metadata = json.loads(metadata_path.read_text())
if 'runtime_feature_compaction' in metadata:
    event('feature_compaction_already_applied')
    sys.exit(0)
history = RUN / 'before_feature_compaction'; history.mkdir(exist_ok=True)
for name in ('solution.py', 'neural_weights.npz', 'MODEL.json'):
    shutil.copy2(stage / name, history / name)
for name in ('44_runtime.json', '44_stream_verification.json', '44_runtime_manifest.json'):
    shutil.copy2(RUN / name, history / name)
with np.load(stage / 'neural_weights.npz') as z:
    w = {k: z[k] for k in z.files}
old_features = w['forest_features'].copy()
old_indices = w['raw_indices'].copy()
mask = old_features >= 128
used = np.unique(old_features[mask].astype(np.int64) - 128)
assert len(used) < len(old_indices)
features = old_features.copy()
features[mask] = 128 + np.searchsorted(used, old_features[mask].astype(np.int64) - 128)
indices = old_indices[used].astype(np.int32)
np.testing.assert_array_equal(old_indices[old_features[mask].astype(np.int64) - 128], indices[features[mask].astype(np.int64) - 128])
np.testing.assert_array_equal(features[~mask], old_features[~mask])
w['forest_features'] = features; w['raw_indices'] = indices
np.savez_compressed(stage / 'neural_weights.npz', **w)
with np.load(history / 'neural_weights.npz') as old:
    for name in old.files:
        if name not in ('raw_indices', 'forest_features'):
            np.testing.assert_array_equal(old[name], w[name])
path = stage / 'solution.py'; source = path.read_text()
source = source.replace('(928,64,128,2,2,224,2)', f'(928,64,128,2,2,{128 + len(indices)},2)')
source = source.replace("np.float64 if k=='forest_leaves' else np.float32",
    "np.float64 if k=='forest_leaves' else np.int32 if k=='raw_indices' else np.float32")
ast.parse(source, feature_version=(3, 11)); path.write_text(source, encoding='utf-8')
metadata['runtime_feature_compaction'] = dict(training_selected_inputs=len(old_indices),
    used_inputs=len(indices), unused_input_gathers_removed=len(old_indices) - len(indices),
    logical_split_features_bitexact=True, thresholds_and_leaf_values_bitexact=True,
    change='Gather only used original features; integer index array; remap split positions without retraining',
    history='runs/v43_47_batch/before_feature_compaction/')
write(metadata_path, metadata)
path = RUN / '44_runtime_manifest.json'; manifest = json.loads(path.read_text())
manifest['hashes'] = {name: hashlib.sha256((stage / name).read_bytes()).hexdigest() for name in manifest['files']}
write(path, manifest)
event('original_feature_gathers_compacted', training_inputs=len(old_indices), runtime_inputs=len(indices), tree_decisions_unchanged=True)
