"""Full-row nonlinear-head training and one-step upper-GRU refinement.

GRU training uses frozen-reference previous states, not long BPTT. Final
validation must roll the refined GRU forward with its own state.
"""

# Allow direct execution while using shared project modules.
import sys
from pathlib import Path as _ProjectPath
_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import time
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from submission3.helpers.finetune_probe import load_grus
from submission3.helpers.refine_features import ROOT,RUN,initialize,prepare

class ResidualHead(nn.Module):
    def __init__(self,inputs=672):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(inputs,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        return self.net(x)

class UpperGRU(nn.Module):
    def __init__(self,transforms):
        super().__init__()
        layers,weights=load_grus()
        self.cell=nn.GRUCell(128,128)
        self.cell.load_state_dict({key.replace('_l0',''):value for key,value in layers[1].state_dict().items()})
        c=transforms['coef']
        for name,value in [('linear',c[113:241]),('square',c[497:625]),
                           ('interaction',c[481:497]),('base_w',weights['onnx::MatMul_186']),
                           ('base_b',weights['reg_head.bias'])]:
            self.register_buffer(name,torch.from_numpy(value.copy()))
    def forward(self,x,previous,a,fixed):
        h=self.cell(x,previous)
        base=h@self.base_w+self.base_b
        p=fixed+h@self.linear+(h*h)@self.square+(a[:,:,None]*base[:,None,:]).flatten(1)@self.interaction
        return p,h

def save_checkpoint(path,state):
    tmp=path.with_suffix('.tmp.pt')
    torch.save(state,tmp)
    for attempt in range(10):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if attempt==9: raise
            time.sleep(.5)

def train(args):
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261011)
    threadpool_limits(1)
    torch.set_num_threads(args.threads)
    transforms=initialize()
    head=ResidualHead()
    gru=UpperGRU(transforms)
    opt_h=torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=1e-4)
    opt_g=torch.optim.AdamW(gru.cell.parameters(),lr=1e-5,weight_decay=0)
    ema_h={k:v.detach().clone() for k,v in head.state_dict().items()}
    ema_g={k:v.detach().clone() for k,v in gru.cell.state_dict().items()}
    done=[]
    gru_done=[]
    updates=0
    path=RUN/'training.pt'
    if path.exists():
        state=torch.load(path,weights_only=False,map_location='cpu')
        head.load_state_dict(state['head'])
        gru.cell.load_state_dict(state['gru'])
        opt_h.load_state_dict(state['opt_h'])
        opt_g.load_state_dict(state['opt_g'])
        ema_h,ema_g=state['ema_h'],state['ema_g']
        done,updates=state['groups'],state['updates']
        gru_done=state.get('gru_groups',done.copy())
    total=10607
    order=np.random.default_rng(20261011).permutation(total).tolist()
    if args.limit: order=order[:args.limit]
    remaining=[g for g in order if g not in set(done)]
    start=time.perf_counter()
    count0=len(done)
    rng=np.random.default_rng(912+len(done))
    log_path=RUN/'training_log.jsonl'
    print(json.dumps({'event':'start','completed':len(done),'remaining':len(remaining),'workers':args.workers}),flush=True)
    def checkpoint():
        state={'head':head.state_dict(),'gru':gru.cell.state_dict(),
               'ema_h':ema_h,'ema_g':ema_g,'opt_h':opt_h.state_dict(),'opt_g':opt_g.state_dict(),
               'groups':done,'gru_groups':gru_done,'updates':updates,'target_rows':len(done)*19901,
               'all_training_sequences':sorted(done)==list(range(total)),
               'method':'Full-data nonlinear temporal residual head; upper-GRU one-step pilot tracked separately'}
        save_checkpoint(path,state)
        (RUN/'training_coverage.json').write_text(json.dumps({k:state[k] for k in
            ['target_rows','all_training_sequences','method','updates']}|{'sequences':len(done),'input_rows':len(done)*20000,
            'upper_gru_training_sequences':len(gru_done),'upper_gru_all_sequences':len(gru_done)==total},indent=2))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={}
        cursor=0
        def enqueue():
            nonlocal cursor
            while cursor<len(remaining) and len(pending)<args.workers:
                g=remaining[cursor]
                pending[g]=pool.submit(prepare,g,ROOT/'datasets/train.parquet',transforms,not args.head_only)
                cursor+=1
        enqueue()
        for group in remaining:
            data=pending.pop(group).result()
            # Hold at most two prefetched sequences, rather than the full dataset.
            enqueue()
            indices=rng.permutation(np.arange(99,20000))
            progress=len(done)/total
            schedule=.1+.9*(1+math.cos(math.pi*progress))/2
            opt_h.param_groups[0]['lr']=3e-4*schedule
            opt_g.param_groups[0]['lr']=1e-5*schedule
            totals=np.zeros(3)
            for offset in range(0,len(indices),args.batch):
                ix=indices[offset:offset+args.batch]
                keys=['features','reference','y']
                if not args.head_only: keys+=['h0','previous','hidden','a','fixed']
                values={k:torch.from_numpy(data[k][ix]) for k in keys}
                y=values['y']
                weights=y.abs()
                weights=weights/weights.mean(dim=0,keepdim=True).clamp_min(1e-5)
                pred=values['reference']+head(values['features'])
                loss_h=(weights*(pred-y).square()).mean()
                opt_h.zero_grad(set_to_none=True)
                loss_h.backward()
                nn.utils.clip_grad_norm_(head.parameters(),5)
                opt_h.step()
                loss_g=torch.tensor(0.)
                if not args.head_only:
                    pred_g,h=gru(values['h0'],values['previous'],values['a'],values['fixed'])
                    loss_g=(weights*(pred_g-y).square()).mean()+2*(h-values['hidden']).square().mean()
                    opt_g.zero_grad(set_to_none=True)
                    loss_g.backward()
                    nn.utils.clip_grad_norm_(gru.cell.parameters(),1)
                    opt_g.step()
                with torch.no_grad():
                    for k,v in head.state_dict().items(): ema_h[k].lerp_(v,.001)
                    if not args.head_only:
                        for k,v in gru.cell.state_dict().items(): ema_g[k].lerp_(v,.001)
                updates+=1
                totals+=np.array([float(loss_h.detach()),float(loss_g.detach()),float((weights*(values['reference']-y).square()).mean())])*len(ix)
            done.append(group)
            if not args.head_only: gru_done.append(group)
            del data,values
            if len(done)%8==0 or len(done)==len(order):
                checkpoint()
                elapsed=time.perf_counter()-start
                speed=(len(done)-count0)/max(elapsed,.001)
                report={'event':'trained','sequences':len(done),'elapsed_seconds':round(elapsed,1),
                        'sequences_per_second':round(speed,3),'estimated_remaining_minutes':round((total-len(done))/max(speed,.001)/60,1),
                        'last_sequence_losses':(totals/19901).tolist()}
                print(json.dumps(report),flush=True)
                with log_path.open('a') as log: log.write(json.dumps(report)+'\n')
    checkpoint()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--batch',type=int,default=8192)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--head-only',action='store_true')
    train(parser.parse_args())
