"""Function-tested channel expansion, followed by a slower physical-time clock."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json,math,shutil,hashlib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from submission10.helpers.model import SpectralNet,optimizer
from submission10.helpers.data import RUN,Reader,features,normalizer
from submission10.helpers.train import save


def expand(state,config):
    c=config['channels'];index=torch.arange(c).repeat(2);project_index=torch.cat((index,index+c));result={}
    for name,value in state.items():
        if name in ('skip.weight','skip.bias','head.bias'):result[name]=value.clone()
        elif name=='head.weight':result[name]=value[:,index].clone()*.5
        elif name=='embed.weight':result[name]=value[index].clone()
        elif name=='embed.bias' or name in ('norm.weight','norm.bias'):result[name]=value[index].clone()
        elif '.project.weight' in name:result[name]=value[project_index][:,index].clone()*.5
        elif '.project.bias' in name:result[name]=value[project_index].clone()
        elif '.mix.weight' in name:result[name]=value[index][:,index].clone()*.5
        else:result[name]=value[index].clone()
    # Opposite output-column perturbations cancel on duplicated channels but
    # give the two copies different gradients. No output/target distillation.
    gen=torch.Generator().manual_seed(100512);noise=torch.randn(2,c,generator=gen)*.001
    result['head.weight'][:,:c]+=noise;result['head.weight'][:,c:]-=noise
    return result


def main():
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    path=RUN/'checkpoint.pt';s=torch.load(path,map_location='cpu',weights_only=False);cfg=s['config']
    if cfg['channels']!=48 or cfg['stride']!=4:
        print('Spectral checkpoint already expanded; no mutation.',flush=True);return
    backup=RUN/f"checkpoint_width48_{s['sequence_epochs']:05d}.pt"
    if not backup.exists():shutil.copy2(path,backup)
    states={name:expand(s[name],cfg) for name in ('model','ema')};wide_config=dict(cfg,channels=96)
    reader=Reader('valid');x,_,_=reader.read(0);f=torch.from_numpy(features(x,normalizer())[None]);checks=[]
    for source in ('model','ema'):
        old=SpectralNet(**cfg);old.load_state_dict(s[source]);old.eval()
        wide=SpectralNet(**wide_config);wide.load_state_dict(states[source]);wide.eval()
        with torch.no_grad():p=old(f,return_states=False)[0];q=wide(f,return_states=False)[0]
        error=float(abs(p-q).max());assert error<5e-5,error
        checks.append(dict(source=source,channels_before=48,channels_after=96,same_clock_prediction_max_error=error))
    # Twice the interval and twice the continuous step preserve physical pole
    # decay/frequency scales. Current-row skip still predicts EVERY event.
    wide_config['stride']=8
    for state in states.values():
        for name in state:
            if name.endswith('memory.log_dt'):state[name]=state[name]+math.log(2)
    model=SpectralNet(**wide_config);model.load_state_dict(states['model']);model.eval()
    with torch.no_grad():prediction=model(f,return_states=False)[0]
    assert torch.isfinite(prediction).all()
    opt=optimizer(model,s['lr']);s.update(model=states['model'],ema=states['ema'],optimizer=opt.state_dict(),config=wide_config,
      warm_restart_update=s['updates'],initialization=f"Random48channelmodel trained on{s['sequence_epochs']}provided-original-fit sequences, then function-tested channel duplication96, antisymmetric head-column perturbations, stride4->8 with twice continuous step; no external data/teacher")
    report=dict(parent_checkpoint=str(backup),parent_sha256=hashlib.sha256(backup.read_bytes()).hexdigest(),
      original_sequence_epochs=s['sequence_epochs'],new_config=wide_config,function_preservation_checks=checks,
      slower_clock='Causal updates every8 events, physical pole steps doubled, current feature skip everyevent',
      optimizer='AdamW moments restarted with50-update warmup; data completion,RNG,global loss and2pass schedule preserved')
    save(path,s);(RUN/'widening.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
