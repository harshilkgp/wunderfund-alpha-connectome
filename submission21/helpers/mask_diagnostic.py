"""Diagnose the fitting mask using fitting data only; never inference inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission21.helpers.core import Reader,RUN,np,json

reader=Reader('valid');groups=list(range(0,1873,4))[::8]
edges=np.asarray([-2.01,-1.5,-1,-.5,-.2,.2,.5,1,1.5,2.01])
count=np.zeros((9,9));selected=np.zeros_like(count);changes=np.zeros((2,3));labels=np.zeros((2,5))
for g in groups:
    x,y,m=reader.read(g);x=x[99:];y=y[99:];m=m[99:]
    a=np.clip(np.searchsorted(edges,y[:,0],side='right')-1,0,8)
    b=np.clip(np.searchsorted(edges,y[:,1],side='right')-1,0,8)
    np.add.at(count,(a,b),1);np.add.at(selected,(a[m],b[m]),1)
    changed=np.any(x[1:,:104]!=x[:-1,:104],axis=1)
    for i,keep in enumerate((~m,m)):
        labels[i]+=np.asarray([keep.sum(),abs(y[keep,0]).sum(),abs(y[keep,1]).sum(),(y[keep,0]**2).sum(),(y[keep,1]**2).sum()])
        changes[i]+=np.asarray([keep[1:].sum(),changed[keep[1:]].sum(),np.any(x[1:,104:]!=x[:-1,104:],axis=1)[keep[1:]].sum()])
rate=selected.sum()/count.sum();prob=(selected+50*rate)/(count+50)
ll=(selected*np.log(prob)+(count-selected)*np.log1p(-prob)).sum()
null=selected.sum()*np.log(rate)+(count-selected).sum()*np.log1p(-rate)
d=dict(groups=groups,scope='Only validation-fit groups, never selection/audit',mask_rate=rate,
       selected_abs_target_mean=(labels[1,1:3]/labels[1,0]).tolist(),
       unselected_abs_target_mean=(labels[0,1:3]/labels[0,0]).tolist(),
       feature_change_rate_unselected_selected=(changes[:,1:]/changes[:,:1]).tolist(),
       target_histogram_mask_logloss_improvement=float((ll-null)/count.sum()),
       target_histogram_count=count.tolist(),target_histogram_mask_count=selected.tolist(),edges=edges.tolist())
(RUN/'mask_diagnostic.json').write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if not k.startswith('target_histogram_') and k!='groups'}))
