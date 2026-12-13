"""Keep the confirmed head as a separate control for new feature corrections."""
from common import *
import forest


if __name__=='__main__':
    setup(4)
    write(RUN/'root_control_plan.json',dict(reason='Initial selected direct and teacher gains are tiny; compare new corrections on the unchanged confirmed representation',
        fitting_rows=1651042,original_and_dense_weights='Same expanded fit population as the adapted-head route',
        selection='Root and adapted bases compared together on468selection sequences; no audit results seen',
        near_tie='Existing fewer-tree/smaller-correction rule; root listed first for exact ties',
        deployment='Still only one final ZIP',external_data=False))
    forest.RUN=RUN/'root_control';forest.RUN.mkdir(exist_ok=True)
    base=forest.Base(dict(option=dict(kind='reference',name='reference42'),gain=0.,every20_gain=0.))
    forest.prepare(base)
    for family in ('hidden','innovation'):forest.train(family)
    event('root_control_training_complete')
