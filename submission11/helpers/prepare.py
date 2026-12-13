"""Cache raw context, BOTH public-model initial states and frozen CNN forecasts."""
from core import *
import json,time,hashlib,gc
from submission8.helpers.data import Reader,features,normalizer
from submission8.helpers.model import TemporalNet
from threadpoolctl import threadpool_limits


def status(phase,**fields):
    d=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**fields)
    path=RUN/'cache_status.json';tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,path);print(json.dumps(d),flush=True)


def main():
    RUN.mkdir(exist_ok=True,parents=True);folder=RUN/'train_cache';folder.mkdir(exist_ok=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_flush_denormal(True);threadpool_limits(limits=1)
    source_plan=ROOT/'runs/v9_recurrent/cache_plan.json';plan=json.loads(source_plan.read_text());n=plan['windows']
    specs=dict(raw=(n,WARM+STEPS,112),initial0=(n,128),initial1=(n,128),tcn=(n,STEPS,2))
    arrays={}
    for key,shape in specs.items():
        p=folder/f'{key}.npy'
        arrays[key]=np.load(p,mmap_mode='r+') if p.exists() else np.lib.format.open_memmap(p,mode='w+',dtype=np.float32,shape=shape)
        assert arrays[key].shape==shape and arrays[key].dtype==np.float32
    fingerprint=hashlib.sha256(source_plan.read_bytes()+(BASE/'legacy_weights.npz').read_bytes()+(BASE/'network_weights.npz').read_bytes()).hexdigest()
    manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint,source_plan=str(source_plan),windows=n,source_public_score=.65484),indent=2))
    cp=folder/'progress.json';done=json.loads(cp.read_text())['sequences'] if cp.exists() else 0
    if done==len(plan['records']):status('cache_complete',sequences=done,total=done);return
    w=weights();lower=upper_session(w,layer=0);upper=upper_session(w)
    cnn=TemporalNet();cnn.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',weights_only=False,map_location='cpu')['model']);cnn.eval()
    norm=normalizer();reader=None;source=None;start=time.perf_counter();first=done
    for i,record in enumerate(plan['records']):
        if i<done:continue
        if source!=record['source']:
            del reader;gc.collect();source=record['source'];reader=Reader(source)
        x,_,_=reader.read(record['group']);h0=encode_lower(lower,x)
        h1=upper.run(['hidden'],{'lower':h0[:,None],'initial':np.zeros((1,1,128),np.float32)})[0][:,0,0]
        with torch.no_grad():tcn=cnn(torch.from_numpy(features(x,norm)[None]))[0].numpy()[0]
        for j,t in enumerate(record['starts']):
            index=record['offset']+j;a=t-WARM;b=t+STEPS
            arrays['raw'][index]=x[a:b]
            arrays['initial0'][index]=h0[a-1] if a else 0
            arrays['initial1'][index]=h1[a-1] if a else 0
            arrays['tcn'][index]=tcn[t:b]
        if (i+1)%8==0 or i+1==len(plan['records']):
            for arr in arrays.values():arr.flush()
            tmp=cp.with_suffix('.tmp.json');tmp.write_text(json.dumps(dict(sequences=i+1,total=len(plan['records']))));os.replace(tmp,cp)
            elapsed=time.perf_counter()-start
            status('joint_context_cache',sequences=i+1,total=len(plan['records']),seconds=round(elapsed,1),
                   remaining_minutes=round(elapsed/max(i+1-first,1)*(len(plan['records'])-i-1)/60,1))
    status('cache_complete',sequences=len(plan['records']),total=len(plan['records']))


if __name__=='__main__':main()
