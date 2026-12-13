"""Gentle spectral adaptation; fitting, selection and audit groups stay separate."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json,time,math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission10.helpers.model import SpectralNet,optimizer
from submission10.helpers.data import RUN,Reader,features,normalizer
from submission10.helpers.train import save


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(4)
    torch.set_num_interop_threads(1);torch.set_flush_denormal(True);torch.manual_seed(100211)
    base=torch.load(RUN/'epoch_2.pt',map_location='cpu',weights_only=False)
    model=SpectralNet(**base['config']);model.load_state_dict(base['ema'])
    opt=optimizer(model,2e-5);ema={k:v.detach().clone() for k,v in model.state_dict().items()}
    norm=normalizer();fit=np.arange(0,1873,4);done={};updates=0;count=0
    denominator=torch.from_numpy(base['loss_denominators']);path=RUN/'adapt_checkpoint.pt'
    if path.exists():
        s=torch.load(path,map_location='cpu',weights_only=False)
        assert s['config']==model.config
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);ema=s['ema'];done=s['done']
        updates=s['updates'];count=s['sequence_epochs'];torch.set_rng_state(s['rng_state'])
    def state():
        return dict(model=model.state_dict(),ema=ema,optimizer=opt.state_dict(),done=done,
          updates=updates,sequence_epochs=count,rng_state=torch.get_rng_state(),config=model.config,
          initialization='Fixed original-pass2 EMA, selected before adaptation; random initial pretraining, no teacher',
          adaptation_source='Provided valid groups%4==0 only; selection%4==2 and odd audit excluded',
          loss='(0.1+0.9*mask)*|clipY|*squared_error / original-fit fixed target denominators, after99warmup rows',
          loss_denominators=denominator.numpy(),mask_is_prediction_input=False,peak_learning_rate=2e-5)
    reader_box={}
    def prepare(batch):
        torch.set_flush_denormal(True)
        if 'reader' not in reader_box:reader_box['reader']=Reader('valid')
        fs=[];ys=[];ms=[]
        for g in batch:
            x,y,m=reader_box['reader'].read(int(g));fs.append(features(x,norm));ys.append(y);ms.append(m)
        return np.stack(fs),np.stack(ys),np.stack(ms)
    started=time.perf_counter();model.train();total=2*len(fit);planned=2*math.ceil(len(fit)/2)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for epoch in range(2):
            completed=set(done.get(epoch,[]))
            if len(completed)==len(fit):
                assert (RUN/f'adapt_epoch_{epoch+1}.pt').exists();continue
            order=fit[np.random.default_rng(100212+epoch).permutation(len(fit))]
            todo=[int(g) for g in order if int(g) not in completed];batches=[todo[i:i+2] for i in range(0,len(todo),2)]
            future=pool.submit(prepare,batches[0])
            for pos,batch in enumerate(batches):
                f,y,m=future.result()
                if pos+1<len(batches):future=pool.submit(prepare,batches[pos+1])
                xx=torch.from_numpy(f);yy=torch.from_numpy(y);mm=torch.from_numpy(m[:,:,None].astype(np.float32))
                p,_=model(xx,return_states=False)
                loss=((.1+.9*mm[:,99:])*yy[:,99:].abs()*(p[:,99:]-yy[:,99:]).square()/denominator).mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite spectral adaptation loss')
                opt.zero_grad(set_to_none=True);loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5))
                if not np.isfinite(grad):raise ValueError('Nonfinite spectral adaptation gradient')
                rate=min((updates+1)/10,1)*(.25+.75*(1+math.cos(math.pi*updates/planned))/2)
                for group,lr in zip(opt.param_groups,(2e-5,4e-6)):group['lr']=lr*rate
                opt.step();updates+=1;count+=len(batch);completed.update(batch);done[epoch]=sorted(completed)
                with torch.no_grad():
                    for key,v in model.state_dict().items():ema[key].mul_(.98).add_(v,alpha=.02)
                if updates%16==0 or pos+1==len(batches):
                    save(path,state());event=dict(phase='spectral_adaptation',pass_number=epoch+1,sequences=count,total=total,
                      updates=updates,seconds=round(time.perf_counter()-started,1),last_loss=float(loss.detach()),gradient_norm=grad)
                    (RUN/'adapt_status.json').write_text(json.dumps(event,indent=2));print(json.dumps(event),flush=True)
                del f,y,m,xx,yy,mm,p,loss
            save(RUN/f'adapt_epoch_{epoch+1}.pt',state())
    save(path,state());print('Spectral adaptation complete.',flush=True)


if __name__=='__main__':main()
