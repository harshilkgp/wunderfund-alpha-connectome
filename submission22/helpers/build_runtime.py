"""Derive the matching flat residual callback from the checked model21 shell."""
from pathlib import Path
root=Path(__file__).resolve().parents[2]
s=(root/'submission21/helpers/runtime.py').read_text()
s=s.replace('Public-scored model14 with one bounded interaction/distribution forecaster.',
            'Public-scored model14 with one bounded recurrent-state residual.')
old='    for j in range(664):z[j]=min(max(head[0][j],low[j]),high[j])'
new='''    for j in range(664):z[j]=min(max(head[0][j],low[j]),high[j])
    for j in range(128):z[664+j]=min(max(gru[0][j],low[664+j]),high[664+j])
    for j in range(128):z[792+j]=min(max(gru[1][j],low[792+j]),high[792+j])
    for k in range(2):z[920+k]=min(max(parent_result[k],low[920+k]),high[920+k])'''
assert s.count(old)==1;s=s.replace(old,new)
old='result[k]=parent_result[k]+blend[k]*(raw[k]-parent_result[k])'
assert s.count(old)==1;s=s.replace(old,'result[k]=parent_result[k]+blend[k]*raw[k]')
old='(664,rank,rank*2,outputs,2,2)'
assert s.count(old)==1;s=s.replace(old,'(922,rank,rank*2,outputs,2,2)')
old='''    np.dot(project,z,h)
    for j in range(len(h)):
        h[j]=np.tanh(h[j]+bproject[j]);q[j]=h[j];q[len(h)+j]=h[j]*h[j]
    np.dot(readout,q,logits)'''
new='''    if len(h)>0:
        np.dot(project,z,h)
        for j in range(len(h)):
            h[j]=np.tanh(h[j]+bproject[j]);q[j]=h[j];q[len(h)+j]=h[j]*h[j]
        np.dot(readout,q,logits)
    else:
        logits[0]=np.float32(0);logits[1]=np.float32(0)'''
assert s.count(old)==1;s=s.replace(old,new)
(root/'submission22/helpers/runtime.py').write_text(s)
print('Wrote922-feature rank16 residual runtime')
