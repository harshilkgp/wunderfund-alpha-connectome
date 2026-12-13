"""Optional, gentle full-backbone adaptation on disjoint supplied sequences.

Valid groups divisible by four fit; group%4==2 selects; odd groups audit. A
nonzero loss on unmasked rows discourages specializing only to the visible mask.
The mask is a loss weight, never a model input.
"""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import json,math,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from submission8.helpers.data import RUN,Reader,features,normalizer
from submission8.helpers.model import TemporalNet
from submission8.helpers.train import atomic_checkpoint


def train():
    torch.set_num_threads(8);threadpool_limits(1,user_api='blas');torch.manual_seed(83101)
    norm=normalizer();reader=Reader('valid');fit=np.arange(0,1873,4)
    model=TemporalNet();base=torch.load(RUN/'epoch_2.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(base['ema']);optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=1e-4)
    ema={k:v.detach().clone() for k,v in model.state_dict().items()};done={};updates=0
    checkpoint=RUN/'adapt_checkpoint.pt';started=time.perf_counter();new=0
    if checkpoint.exists():
        s=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(s['model']);ema=s['ema']
        optimizer.load_state_dict(s['optimizer']);done=s['done'];updates=s['updates'];torch.set_rng_state(s['rng_state'])
    def save():
        state=dict(model=model.state_dict(),ema=ema,optimizer=optimizer.state_dict(),done=done,updates=updates,
            rng_state=torch.get_rng_state(),architecture='Same new TCN; full-backbone fine-tuning',
            original_train_pretraining_sequence_epochs=19092,adaptation_sequences_per_pass=len(fit),adaptation_passes=2,
            adaptation_source='Only supplied valid groups%4==0; selection%4==2 and odd audit excluded',
            adaptation_loss='Mean (0.1 + 0.9*is_scored) * |clip(y,-2,2)| * (prediction-clip(y,-2,2))^2 after warmup',
            mask_is_prediction_input=False,peak_learning_rate=2e-5)
        atomic_checkpoint(checkpoint,state)
        event=dict(phase='full_backbone_adaptation',updates=updates,total=2*len(fit),new=new,seconds=round(time.perf_counter()-started,1))
        (RUN/'adapt_status.json').write_text(json.dumps(event,indent=2));print(json.dumps(event),flush=True)
    for epoch in range(2):
        order=fit[np.random.default_rng(83102+epoch).permutation(len(fit))];completed=set(done.get(epoch,[]))
        if len(completed)==len(fit):
            epoch_file=RUN/f'adapt_epoch_{epoch+1}.pt'
            if not epoch_file.exists():
                if any(done.get(j,[]) for j in range(epoch+1,2)):raise ValueError('Historical adaptation checkpoint is missing')
                atomic_checkpoint(epoch_file,dict(model=model.state_dict(),ema=ema,channels=48,updates=updates,
                    adaptation_source='valid groups%4==0 only',original_train_pretraining_sequence_epochs=19092))
            continue
        todo=[int(g) for g in order if int(g) not in completed]
        def prepare(g):
            x,y,mask=reader.read(g);return g,features(x,norm),y,mask
        model.train()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(prepare,todo[0])
            for pos,g in enumerate(todo):
                group,f,y,mask=future.result()
                future=pool.submit(prepare,todo[pos+1]) if pos+1<len(todo) else None
                xt=torch.from_numpy(f[None]);yt=torch.from_numpy(y[None]);m=torch.from_numpy(mask[None,:,None].astype(np.float32))
                p=model(xt)[0];loss=((.1+.9*m[:,99:])*yt[:,99:].abs()*(p[:,99:]-yt[:,99:]).square()).mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite adaptation loss')
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                progress=updates/(2*len(fit));optimizer.param_groups[0]['lr']=2e-5*(.25+.75*(1+math.cos(math.pi*progress))/2)
                optimizer.step();updates+=1;new+=1
                with torch.no_grad():
                    for k,v in model.state_dict().items():ema[k].mul_(.98).add_(v,alpha=.02)
                completed.add(group);done[epoch]=sorted(completed)
                if new%32==0:save()
                del xt,yt,m,p,loss,f,y,mask
        save()
        atomic_checkpoint(RUN/f'adapt_epoch_{epoch+1}.pt',dict(model=model.state_dict(),ema=ema,channels=48,updates=updates,
            adaptation_source='valid groups%4==0 only',original_train_pretraining_sequence_epochs=19092))
    return checkpoint


if __name__=='__main__':
    torch.set_num_interop_threads(1);np.finfo(np.float32);np.finfo(np.float64);torch.set_flush_denormal(True)
    train()
