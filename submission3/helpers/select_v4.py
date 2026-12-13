"""Select inexpensive readout/shape hyperparameters using even validation groups.

No fitting of neural weights or use of audit labels in selection. Existing
full-data checkpoints supply all predictions. Run from the repository root.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import json
import numpy as np
from utils import weighted_pearson

RUN = ROOT / 'runs/selection_v4'

def transform(p, scale, power):
    return (scale * np.sign(p) * np.abs(p)**power).astype(np.float32)

def select():
    RUN.mkdir(exist_ok=True)
    data = dict(np.load(ROOT/'runs/refinement_v3/validation_predictions.npz'))
    assert len(np.unique(data['group'])) == 1873
    selection = np.flatnonzero(data['group'] % 2 == 0)
    # Screen on selection rows only; confirm finalists on ALL selection rows.
    screen = np.random.default_rng(20261017).choice(selection, min(180000, len(selection)), replace=False)
    report = {'selection': 'even validation groups', 'audit': 'odd validation groups',
              'validation_sequences': 1873, 'scored_rows': len(data['y']), 'candidates': {}}
    results = {}
    for family in ('linear', 'nonlinear'):
        config = []
        prediction = np.empty_like(data['reference'])
        for k in range(2):
            source = 'linear_ridge_0.1' if k == 0 else 'linear_ridge_1e-05'
            y = data['y'][screen, k]
            ref = data['reference'][screen, k]
            lin = data[source][screen, k]
            correction = data['head'][screen, k] - ref
            finalists = []
            for lb in (0., .5, 1.):
                for hb in ((0.,) if family == 'linear' else (.5, 1., 1.5)):
                    p = ref + lb*(lin-ref) + hb*correction
                    for power in (.7, .85, 1., 1.15, 1.3):
                        for scale in (.5, .75, 1., 1.25, 1.5):
                            cfg = dict(source=source, linear_blend=lb, head_blend=hb, scale=scale, power=power)
                            finalists.append((weighted_pearson(y, transform(p, scale, power)), cfg))
            finalists.sort(key=lambda pair: pair[0], reverse=True)
            best = (-np.inf, None)
            for _, cfg in finalists[:12]:
                p = (data['reference'][selection,k] + cfg['linear_blend']*(
                    data[source][selection,k]-data['reference'][selection,k]) + cfg['head_blend']*(
                    data['head'][selection,k]-data['reference'][selection,k]))
                score = weighted_pearson(data['y'][selection,k], transform(p, cfg['scale'], cfg['power']))
                if score > best[0]: best = (score, cfg)
            cfg = best[1]
            config.append(cfg)
            p = (data['reference'][:,k] + cfg['linear_blend']*(data[source][:,k]-data['reference'][:,k])
                 + cfg['head_blend']*(data['head'][:,k]-data['reference'][:,k]))
            prediction[:,k] = transform(p, cfg['scale'], cfg['power'])
            print(json.dumps({'family':family, 'target':k, 'selection_score':best[0], 'config':cfg}), flush=True)
        results[family] = prediction
        report['candidates'][family] = {'targets':config}
    # Freeze settings before opening audit labels for scoring.
    (RUN/'selection_config.json').write_text(json.dumps(report, indent=2))
    old = json.loads((ROOT/'submission3/MODEL.json').read_text())['validation']['candidates']['combo_head']
    for family, prediction in results.items():
        entry = report['candidates'][family]
        for split, mask in [('selection', data['group']%2 == 0), ('audit',data['group']%2 == 1),
                            ('full', np.ones(len(prediction),bool))]:
            scores = [weighted_pearson(data['y'][mask,k], prediction[mask,k]) for k in range(2)]
            entry[split] = dict(t0=scores[0], t1=scores[1], mean=float(np.mean(scores)))
            entry[split]['gain_vs_submission3'] = float(np.mean(scores)-np.mean(old[split]))
        # Report group-quarter stability without selecting further parameters.
        entry['audit_quarters'] = []
        for quarter in range(4):
            mask = (data['group']%2 == 1) & (data['group']//470 == quarter)
            entry['audit_quarters'].append([weighted_pearson(data['y'][mask,k],prediction[mask,k]) for k in range(2)])
    (RUN/'validation_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    select()
