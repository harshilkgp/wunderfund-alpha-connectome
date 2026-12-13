"""Resumable causal-window BPTT of an initialized upper GRU.

Only original-train fitting groups and valid groups %4==0 enter this run.
No selection/audit labels or scoring masks become input features.
"""
from core import *
import argparse,hashlib,json,math,time,gc
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from submission2.helpers.improve_model import read_group
from submission8.helpers.data import splits


def atomic_json(path,value):
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value,indent=2))
    os.replace(tmp,path)


def status(phase,**kwargs):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs)
    atomic_json(RUN/'status.json',d)
    print(json.dumps(d),flush=True)


def save(path,state):
    tmp=path.with_suffix('.tmp.pt')
    torch.save(state,tmp)
    for attempt in range(10):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.3)


def plan():
    RUN.mkdir(parents=True,exist_ok=True)
    path=RUN/'cache_plan.json'
    if path.exists():return json.loads(path.read_text())
    fit,holdout=splits()
    rng=np.random.default_rng(82110)
    groups=rng.permutation(fit)[:640]
    records=[];offset=0
    for source,indices,count in [('train',groups,8),('valid',range(0,1873,4),12)]:
        for group in indices:
            edges=np.linspace(WARM,20000-STEPS+1,count+1,dtype=int)
            starts=[int(rng.integers(a,b)) for a,b in zip(edges[:-1],edges[1:])]
            records.append(dict(source=source,group=int(group),offset=offset,starts=starts))
            offset+=count
    result=dict(seed=82110,original_fit_groups=640,validation_fit_groups=469,
                warmup=WARM,gradient_steps=STEPS,windows=offset,records=records,
                upper_initialization='Organizers GRU, same as submission4',
                window_initial_state='Original hidden state before 1024 warmup rows; own updated recurrence thereafter, with no teacher substitution',
                supervision='Original rows 0.2; valid fitting rows 0.1+0.9*is_scored; |clip(y)| weighted squared error',
                original_holdout_excluded=holdout.tolist(),
                source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    atomic_json(path,result)
    return result


def array_specs(n):
    return dict(lower=(n,WARM+STEPS,128),initial=(n,128),
                fixed=(n,STEPS,74),target=(n,STEPS,2),row_weight=(n,STEPS))


def build_cache():
    spec=plan();folder=RUN/'train_cache';folder.mkdir(exist_ok=True)
    specs=array_specs(spec['windows']);arrays={}
    for name,shape in specs.items():
        path=folder/f'{name}.npy'
        if path.exists():
            arr=np.load(path,mmap_mode='r+')
            if arr.shape!=shape or arr.dtype!=np.float32:raise ValueError(f'Cache mismatch: {name}')
        else:arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=shape)
        arrays[name]=arr
    cp=folder/'progress.json'
    done=json.loads(cp.read_text())['sequences'] if cp.exists() else 0
    if done==len(spec['records']):return spec
    encoder=baseline_encoder();reader=None;reader_source=None
    start=time.perf_counter();first=done
    for i,record in enumerate(spec['records']):
        if i<done:continue
        source=record['source']
        if source!=reader_source:
            del reader
            gc.collect()
            reader=pq.ParquetFile(ROOT/f'datasets/{source}.parquet',memory_map=True)
            reader_source=source
        table,seq,need,x,y=read_group(reader,record['group'])
        lower,upper=encode(encoder,x)
        fixed=fixed_features(x)
        row_weight=(.1+.9*table['is_scored'].to_numpy().astype(np.float32)) if source=='valid' else np.full(20000,.2,np.float32)
        y=np.clip(y,-2,2)
        for j,t in enumerate(record['starts']):
            index=record['offset']+j;a=t-WARM;b=t+STEPS
            arrays['lower'][index]=lower[a:b]
            arrays['initial'][index]=upper[a-1] if a else 0
            arrays['fixed'][index]=fixed[t:b]
            arrays['target'][index]=y[t:b]
            arrays['row_weight'][index]=row_weight[t:b]
        if (i+1)%8==0 or i+1==len(spec['records']):
            for arr in arrays.values():arr.flush()
            atomic_json(cp,dict(sequences=i+1,total=len(spec['records'])))
            elapsed=time.perf_counter()-start
            status('causal_window_cache',sequences=i+1,total=len(spec['records']),
                   windows=record['offset']+len(record['starts']),
                   seconds=round(elapsed,1),
                   remaining_minutes=round(elapsed/max(i+1-first,1)*(len(spec['records'])-i-1)/60,1))
    del arrays,reader,encoder
    gc.collect()
    return spec


def train(args):
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    threadpool_limits(limits=1)
    spec=build_cache()
    if args.cache_only:return
    arrays={name:np.load(RUN/f'train_cache/{name}.npy',mmap_mode='r') for name in array_specs(spec['windows'])}
    # Fixed GLOBAL per-target loss denominators; there is no sequence-by-sequence
    # reweighting or per-batch normalization of absolute labels.
    total=np.zeros(2)
    count=0
    for start in range(0,spec['windows'],64):
        y=np.asarray(arrays['target'][start:start+64],np.float64)
        w=abs(y)*np.asarray(arrays['row_weight'][start:start+64],np.float64)[...,None]
        total+=(w*y*y).sum((0,1));count+=y.shape[0]*y.shape[1]
    denom=torch.from_numpy(np.maximum(total/count,1e-4).astype(np.float32))
    torch.manual_seed(82111)
    model=RecurrentModel()
    optimizer=torch.optim.AdamW(model.upper.parameters(),lr=args.lr,weight_decay=1e-4)
    ema={k:v.detach().clone() for k,v in model.upper.state_dict().items()}
    checkpoint=RUN/'checkpoint.pt'
    done=0;updates=0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['plan_sha256']!=hashlib.sha256((RUN/'cache_plan.json').read_bytes()).hexdigest():
            raise ValueError('Checkpoint belongs to a different data plan')
        if state['epochs']!=args.epochs or state['lr']!=args.lr or state['batch']!=args.batch:
            raise ValueError('Preserve the original training schedule when resuming')
        model.upper.load_state_dict(state['model']);ema=state['ema']
        optimizer.load_state_dict(state['optimizer']);done=state['windows'];updates=state['updates']
    total_windows=spec['windows']*args.epochs
    start=time.perf_counter();first=done;loss_sum=0.;loss_n=0
    plan_sha=hashlib.sha256((RUN/'cache_plan.json').read_bytes()).hexdigest()
    def checkpoint_state():
        return dict(model=model.upper.state_dict(),ema=ema,optimizer=optimizer.state_dict(),
                    windows=done,updates=updates,epochs=args.epochs,lr=args.lr,batch=args.batch,
                    loss_denominators=denom.numpy(),plan_sha256=plan_sha,
                    method='Free-running 1024-row burn-in and 256-row truncated BPTT of upper GRU; frozen lower GRU and exact submission4 readout')
    for epoch in range(args.epochs):
        if done>=(epoch+1)*spec['windows']:continue
        order=np.random.default_rng(82112+epoch).permutation(spec['windows'])
        skipped=max(done-epoch*spec['windows'],0)
        for begin in range(skipped,spec['windows'],args.batch):
            indices=order[begin:begin+args.batch]
            lower=torch.from_numpy(np.array(arrays['lower'][indices],copy=True))
            initial=torch.from_numpy(np.array(arrays['initial'][indices][None],copy=True))
            fixed=torch.from_numpy(np.array(arrays['fixed'][indices],copy=True))
            y=torch.from_numpy(np.array(arrays['target'][indices],copy=True))
            rw=torch.from_numpy(np.array(arrays['row_weight'][indices],copy=True))
            fraction=done/total_windows
            schedule=.2+.8*(1+math.cos(math.pi*fraction))/2
            optimizer.param_groups[0]['lr']=args.lr*schedule
            with torch.no_grad():_,hidden=model.upper(lower[:,:WARM],initial)
            pred,_=model(lower[:,WARM:],hidden.detach(),fixed)
            loss=(rw[...,None]*y.abs()*(pred-y).square()/denom).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient=float(torch.nn.utils.clip_grad_norm_(model.upper.parameters(),1.))
            if not np.isfinite(gradient):raise ValueError('Nonfinite recurrent gradient')
            optimizer.step()
            with torch.no_grad():
                for k,v in model.upper.state_dict().items():ema[k].lerp_(v,.005)
            updates+=1;done+=len(indices)
            loss_sum+=float(loss.detach())*len(indices);loss_n+=len(indices)
            if updates%32==0 or begin+args.batch>=spec['windows']:
                save(checkpoint,checkpoint_state())
                elapsed=time.perf_counter()-start
                status('recurrent_bptt',pass_number=epoch+1,windows=done,total=total_windows,
                       updates=updates,seconds=round(elapsed,1),
                       recent_loss=loss_sum/max(loss_n,1),gradient_norm=gradient,
                       learning_rate=optimizer.param_groups[0]['lr'],
                       remaining_minutes=round(elapsed/max(done-first,1)*(total_windows-done)/60,1))
                loss_sum=0.;loss_n=0
        save(RUN/f'epoch_{epoch+1}.pt',checkpoint_state())
    status('training_complete',windows=done,updates=updates,gradient_target_rows=done*STEPS,
           context_rows=done*(WARM+STEPS))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--lr',type=float,default=2e-5)
    parser.add_argument('--cache-only',action='store_true')
    train(parser.parse_args())
