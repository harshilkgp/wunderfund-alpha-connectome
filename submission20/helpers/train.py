"""Fit to frozen16teacher outputs on FIT groups only; no held-out labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission20.helpers.core import *
from threadpoolctl import threadpool_limits


def main():
    threadpool_limits(1);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    if (RUN/'training_complete.json').exists():return
    folder=ROOT/'runs/v16_conditional/train_cache';data={k:np.load(folder/f'{k}.npy',mmap_mode='r') for k in ('x','base','experts')};n=len(data['x'])
    old=ROOT/'runs/v12_latent/train_cache';y=np.load(old/'y.npy',mmap_mode='r')[::2];source=np.array(np.load(old/'weight.npy',mmap_mode='r')[::2],np.float64);source[:163840]=1;source[163840:]=.25+.75*(source[163840:]>.5)
    head=ConditionalHead();head.load_state_dict(teacher_candidates()[C16['name']]);head.eval();mean=head.mean.numpy().copy();std=head.std.numpy().copy()
    gram=np.zeros((457,457));rhs=np.zeros(457);sumw=0.;sumt=0.;squaret=0.;start=time.perf_counter()
    for a in range(0,n,8192):
        b=min(a+8192,n);features=np.array(data['x'][a:b]);base=np.array(data['base'][a:b]);experts=np.array(data['experts'][a:b])
        with torch.no_grad():p=head(torch.from_numpy(features),torch.from_numpy(experts),torch.from_numpy(base)).numpy()
        target=(p[:,1]-base[:,1]).astype(np.float64)*C16['blends'][1]
        z=np.column_stack((np.clip((features-mean)/std,-8,8),np.ones(b-a))).astype(np.float64);w=source[a:b]*abs(y[a:b,1].astype(np.float64));weighted=z*w[:,None]
        gram+=z.T@weighted;rhs+=z.T@(w*target);sumw+=w.sum();sumt+=w@target;squaret+=w@(target*target)
        if a//8192%16==0:event('teacher_distillation_statistics',rows=b,total=n,seconds=round(time.perf_counter()-start,1))
    gram/=sumw;rhs/=sumw;variance=squaret/sumw-(sumt/sumw)**2;names=[];coefs=[];reports=[]
    for ridge in (.0001,.001,.01):
        regularizer=ridge*np.maximum(np.diag(gram),.01);regularizer[-1]=1e-10
        coef=np.linalg.solve(gram+np.diag(regularizer),rhs);sse=squaret/sumw-2*coef@rhs+coef@gram@coef
        name=f'ridge{ridge:g}';names.append(name);coefs.append(coef.astype(np.float32));reports.append(dict(name=name,teacher_weighted_r2=float(1-sse/variance)))
    np.savez(RUN/'fits.npz',names=np.asarray(names),mean=mean,std=std,**{f'coef_{i}':v for i,v in enumerate(coefs)})
    report=dict(rows=n,parameters=457,teacher=C16['name'],teacher_target='Frozen conditional16final target1correction including0.25shrinkage',fits=reports,
        fit_groups='640originalfit+469valid%4==0',source_weights='original1;valid.25+.75mask;abs clipped target1 weights for distillation',held_out_labels_used=False,
        inference='One456feature linear reduction plus the frozen target0calibration; all backbones unchanged')
    (RUN/'training_complete.json').write_text(json.dumps(report,indent=2));event('teacher_distillation_complete',**report)


if __name__=='__main__':main()
