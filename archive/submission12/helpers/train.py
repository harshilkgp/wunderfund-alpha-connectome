"""Fit a small readout without changing either network's recurrent dynamics."""
from core import *
from threadpoolctl import threadpool_limits
import math


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True);torch.manual_seed(120210)
    folder=RUN/'train_cache';data={k:np.load(folder/f'{k}.npy',mmap_mode='r') for k in ('x','y','base','weight')}
    with np.load(RUN/'normalizer.npz') as z:original_end=int(z['normalization_rows'])
    # Four times as many sampled valid-fit rows per sequence; rebalance the
    # original source to0.5 instead of the cache's0.2, keeping actual mask
    # weighting only in the loss. Normalize globally under this SAME mixture.
    weights=np.array(data['weight'],dtype=np.float64);weights[:original_end]*=2.5
    yy=np.array(data['y'],dtype=np.float64)
    denominator=torch.from_numpy(np.maximum((weights[:,None]*abs(yy)*yy*yy).mean(0),1e-5).astype(np.float32));del weights,yy
    model=FusionNet();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
    ema={k:v.detach().clone() for k,v in model.state_dict().items()};parameters=set(dict(model.named_parameters()))
    updates=0;completed={};checkpoint=RUN/'checkpoint.pt';batch=4096;n=len(data['x']);chunks=math.ceil(n/batch);planned=chunks*8
    if checkpoint.exists():
        s=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(s['model']);ema=s['ema'];opt.load_state_dict(s['optimizer'])
        updates=s['updates'];completed=s['completed'];torch.set_rng_state(s['rng_state'])
    def state():
        return dict(model=model.state_dict(),ema=ema,optimizer=opt.state_dict(),updates=updates,completed=completed,
          rng_state=torch.get_rng_state(),epochs=8,rows=n,chunk_size=batch,loss_denominators=denominator.numpy(),
          initialization='Frozen public9 GRUs/CNN; zero-initialized residual output and linear skip',
          train_rule='640originalfit+469validfit%4==0; seeded uniform samples, frozen full free-running20k backbone contexts; input norm originalfit only',
          loss='Global fixed per-target-normalized (0.5orig or0.1+0.9mask valid)*abs(clipY)*MSE plus0.002weighted residual-size penalty',
          scoring_mask_is_prediction_input=False)
    start=time.perf_counter();model.train()
    for epoch in range(8):
        done=set(completed.get(epoch,[]))
        if len(done)==chunks:assert (RUN/f'epoch_{epoch+1}.pt').exists();continue
        order=np.random.default_rng(120211+epoch).permutation(chunks)
        for chunk in order:
            chunk=int(chunk)
            if chunk in done:continue
            a=chunk*batch;b=min(a+batch,n)
            xx=torch.from_numpy(np.array(data['x'][a:b]));yy=torch.from_numpy(np.array(data['y'][a:b]))
            base=torch.from_numpy(np.array(data['base'][a:b]));weight=np.array(data['weight'][a:b,None])
            weight[:max(0,min(b,original_end)-a)]*=2.5;ww=torch.from_numpy(weight)
            p=model(xx,base);loss=(ww*yy.abs()*((p-yy).square()+.002*(p-base).square())/denominator).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite latent-fusion loss')
            opt.zero_grad(set_to_none=True);loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5))
            if not np.isfinite(grad):raise ValueError('Nonfinite latent-fusion gradient')
            rate=min((updates+1)/30,1)*(.1+.9*(1+math.cos(math.pi*updates/planned))/2)
            opt.param_groups[0]['lr']=3e-4*rate;opt.step();updates+=1;done.add(chunk);completed[epoch]=sorted(done)
            with torch.no_grad():
                decay=min(.99,(1+updates)/(10+updates))
                for key,v in model.state_dict().items():
                    if key in parameters:ema[key].mul_(decay).add_(v,alpha=1-decay)
            if updates%64==0:
                save(checkpoint,state());event('latent_readout_training',pass_number=epoch+1,updates=updates,total_updates=planned,
                  last_loss=float(loss.detach()),seconds=round(time.perf_counter()-start,1))
        save(RUN/f'epoch_{epoch+1}.pt',state());save(checkpoint,state())
        event('latent_readout_pass_complete',pass_number=epoch+1,updates=updates,total_updates=planned,seconds=round(time.perf_counter()-start,1))
    event('latent_readout_training_complete',updates=updates,total_updates=planned)


if __name__=='__main__':main()
