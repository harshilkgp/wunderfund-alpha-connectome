"""Resumable end-to-end TCN training on complete 20,000-row sequences."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='4'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,json,time,gc,math,copy
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission8.helpers.data import RUN,Reader,normalizer,features,splits
from submission8.helpers.model import TemporalNet
from utils import GlobalAccumulator


def atomic_checkpoint(path,state):
    temporary=path.with_name(path.stem+'.tmp.pt');torch.save(state,temporary)
    for attempt in range(10):
        try:os.replace(temporary,path);return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.2)


def screen(model,ema,norm,train_reader,valid_reader,completed):
    rng_state=torch.get_rng_state();avg=TemporalNet();torch.set_rng_state(rng_state)
    avg.load_state_dict(ema);avg.eval();model.eval()
    _,holdout=splits();valid=np.random.default_rng(82202).permutation(np.arange(0,1873,2))[:32]
    screens={}
    for label,reader,groups in [('valid_selection',valid_reader,valid),('original_train_holdout',train_reader,holdout[:16])]:
        acc={k:{d:GlobalAccumulator() for d in ('official','every20')} for k in ('raw','ema')}
        for g in groups:
            x,y,mask=reader.read(g);f=features(x,norm);t=torch.from_numpy(f[None]);alternate=np.arange(20000)>=99;alternate&=(np.arange(20000)-99)%20==0
            with torch.no_grad():
                for name,net in [('raw',model),('ema',avg)]:
                    prediction=net(t)[0].numpy()[0]
                    acc[name]['official'].add(y,prediction,mask);acc[name]['every20'].add(y,prediction,alternate)
        screens[label]={name:{d:a.result() for d,a in domains.items()} for name,domains in acc.items()}
    report=dict(completed_sequence_epochs=completed,pilot=True,splits=screens)
    (RUN/f'screen_{completed:05d}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(event='screen',sequences=completed,scores={s:{m:round(v['official']['weighted_pearson'],6) for m,v in a.items()} for s,a in screens.items()})),flush=True)
    model.train();return report


def train(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    threadpool_limits(1,user_api='blas');torch.manual_seed(82101)
    RUN.mkdir(exist_ok=True,parents=True);reader=Reader('train');norm=normalizer(reader)
    model=TemporalNet();optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-4)
    ema={k:v.detach().clone() for k,v in model.state_dict().items()};done={};updates=0;sequence_epochs=0
    checkpoint=RUN/'checkpoint.pt';fit,holdout=splits()
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(state['model']);ema=state['ema']
        optimizer.load_state_dict(state['optimizer']);done=state['done'];updates=state['updates'];sequence_epochs=state['sequence_epochs']
        torch.set_rng_state(state['rng_state'])
    started=time.perf_counter();new=0;valid_reader=None;model.train();optimizer.zero_grad(set_to_none=True)
    planned_updates=math.ceil(len(fit)*args.epochs/2)
    def save(event='checkpoint'):
        state=dict(model=model.state_dict(),ema=ema,optimizer=optimizer.state_dict(),done=done,updates=updates,
            sequence_epochs=sequence_epochs,rng_state=torch.get_rng_state(),channels=48,epochs=args.epochs,
            training_rule='90% original train, fixed shuffled sequence split; original train holdout excluded',
            target_rows=sequence_epochs*19901,context_rows=sequence_epochs*20000,architecture='New 6-layer gated causal dilated convolution, 48 channels',
            normalization='Only 128 fit-split groups; unweighted input statistics',loss='Mean |clip(y,-2,2)| * (prediction-clip(y,-2,2))^2; no per-batch weight renormalization')
        atomic_checkpoint(checkpoint,state)
        status=dict(event=event,sequence_epochs=sequence_epochs,new_sequence_epochs=new,updates=updates,
            elapsed_seconds=round(time.perf_counter()-started,1),fit_sequences_per_epoch=len(fit),epochs=args.epochs,
            rows_per_second=round(new*20000/max(time.perf_counter()-started,.001),1),
            pid=os.getpid(),torch_threads=args.threads,screen_every=args.screen_every)
        (RUN/'status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
    for epoch in range(args.epochs):
        order=fit[np.random.default_rng(82300+epoch).permutation(len(fit))]
        completed=set(done.get(epoch,[]));todo=[int(g) for g in order if int(g) not in completed]
        if len(completed)==len(fit):
            # A resumed second pass must not overwrite the historical first-
            # pass weights with the current, later-pass network.
            epoch_file=RUN/f'epoch_{epoch+1}.pt'
            if not epoch_file.exists():
                if any(done.get(j,[]) for j in range(epoch+1,args.epochs)):
                    raise ValueError('A historical epoch checkpoint is missing and cannot be reconstructed from later weights')
                atomic_checkpoint(epoch_file,dict(model=model.state_dict(),ema=ema,channels=48,sequence_epochs=sequence_epochs))
            continue
        if args.max_new_groups:todo=todo[:max(0,args.max_new_groups-new)]
        def prepare(g):
            x,y,_=reader.read(g);return g,features(x,norm),y
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(prepare,todo[0]) if todo else None
            for pos,g in enumerate(todo):
                group,f,y=future.result()
                future=pool.submit(prepare,todo[pos+1]) if pos+1<len(todo) else None
                xt=torch.from_numpy(f[None]);yt=torch.from_numpy(y[None])
                prediction,_=model(xt)
                loss=(yt[:,99:].abs()*(prediction[:,99:]-yt[:,99:]).square()).mean()/2
                if not torch.isfinite(loss):raise ValueError(f'Nonfinite training loss at group {g}')
                loss.backward()
                completed.add(group);sequence_epochs+=1;new+=1
                if sequence_epochs%2==0:
                    updates+=1
                    progress=min(updates/max(planned_updates,1),1.)
                    warmup=min(updates/50.,1.)
                    optimizer.param_groups[0]['lr']=5e-4*warmup*(.1+.9*(1+math.cos(math.pi*progress))/2)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                    optimizer.step();optimizer.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        rate=min(.995,(1+updates)/(10+updates))
                        for k,v in model.state_dict().items():ema[k].mul_(rate).add_(v,alpha=1-rate)
                done[epoch]=sorted(completed)
                if new%32==0:save()
                if args.screen_every and sequence_epochs%args.screen_every==0 and sequence_epochs%2==0:
                    valid_reader=valid_reader or Reader('valid')
                    screen(model,ema,norm,reader,valid_reader,sequence_epochs)
                del xt,yt,prediction,loss,f,y
        save('epoch_complete' if len(completed)==len(fit) else 'pilot_complete')
        if len(completed)==len(fit):
            atomic_checkpoint(RUN/f'epoch_{epoch+1}.pt',dict(model=model.state_dict(),ema=ema,channels=48,sequence_epochs=sequence_epochs))
        if args.max_new_groups and new>=args.max_new_groups:break
    return model,ema,norm


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=2);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-new-groups',type=int,default=0);p.add_argument('--screen-every',type=int,default=512)
    a=p.parse_args()
    if a.max_new_groups%2:raise ValueError('Pilot size must be even, to checkpoint complete optimizer steps')
    train(a)
