"""Reuse the checked deployment/isolated/reporting protocol with model22 names."""
from pathlib import Path
import shutil,ast
root=Path(__file__).resolve().parents[2]
source=root/'submission21/helpers';target=root/'submission22/helpers'
for name in ('deploy.py','report.py','finish.py','verify_isolated.py'):
    s=(source/name).read_text()
    s=s.replace('submission21','submission22').replace('v21_quadratic','v22_state_residual')
    s=s.replace('rank24','rank16').replace('rank-24','rank-16')
    s=s.replace('Exact public14 plus one bounded rank16 quadratic/distributional forecaster',
                'Exact public14 plus one bounded rank16 recurrent-state correlation-gradient residual')
    s=s.replace('The broader quadratic/distributional experiment21 finished',
                'The broader recurrent-state residual experiment22 finished')
    if name=='deploy.py':
        # Keep the source of the frozen parent readout explicit.
        s=s.replace('from submission22.helpers.evaluate import apply,apply14,C14,public14_head',
                    'from submission21.helpers.evaluate import apply,apply14,C14,public14_head\nfrom submission14.helpers.core import Encoder')
    ast.parse(s,feature_version=(3,11));(target/name).write_text(s)
print('Wrote model22 deployment, reporting, workflow and isolated verification')
