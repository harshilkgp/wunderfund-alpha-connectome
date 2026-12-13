"""Batch independent GRU rollouts; every sequence retains its own zero state."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission22.helpers.core import *
from submission11.helpers.core import JointNet
from submission11.helpers.evaluate import numpy_head,gru_readout
from submission12.helpers.fast_features import cnn_features,fixed_features_at
from submission8.helpers.data import normalizer
from submission8.helpers.model import TemporalNet
from submission8.helpers.evaluate import calibrate
from concurrent.futures import ThreadPoolExecutor


def session(weights):
    import onnxruntime as ort
    from onnx import helper,TensorProto,numpy_helper
    initializers=[]
    for layer in (0,1):
        for kind in ('w','r','b'):initializers.append(numpy_helper.from_array(weights[f'{kind}{layer}'][None],f'{kind}{layer}'))
    initializers.append(numpy_helper.from_array(np.array([1],np.int64),'axis'))
    nodes=[helper.make_node('GRU',['x','w0','r0','b0','','s0'],['h0','end0'],hidden_size=128,linear_before_reset=1),
           helper.make_node('Squeeze',['h0','axis'],['lower']),
           helper.make_node('GRU',['lower','w1','r1','b1','','s1'],['h1','end1'],hidden_size=128,linear_before_reset=1)]
    graph=helper.make_graph(nodes,'independent_batched_grus',[
        helper.make_tensor_value_info('x',TensorProto.FLOAT,['steps','batch',112]),
        helper.make_tensor_value_info('s0',TensorProto.FLOAT,[1,'batch',128]),
        helper.make_tensor_value_info('s1',TensorProto.FLOAT,[1,'batch',128])],
        [helper.make_tensor_value_info(k,TensorProto.FLOAT,['steps',1,'batch',128]) for k in ('h0','h1')],initializers)
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)],ir_version=8)
    opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    opts.add_session_config_entry('session.set_denormal_as_zero','1')
    return ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])


class BatchedExtractor:
    def __init__(self):
        joint=JointNet();joint.eval();self.session=session(joint.export_grus());self.head=numpy_head(joint)
        self.cnn=TemporalNet();self.cnn.load_state_dict(torch.load(ROOT/'runs/v8_tcn/adapt_epoch_1.pt',map_location='cpu',weights_only=False)['model']);self.cnn.eval()
        self.norm=normalizer();self.pool=ThreadPoolExecutor(max_workers=1)
        with np.load(ROOT/'submission9/legacy_weights.npz') as z:self.legacy={k:z[k] for k in z.files}
        with np.load(ROOT/'submission9/stack.npz') as z:self.stack={k:z[k] for k in z.files}
    def extract(self,xs,rowsets):
        def recurrent():
            torch.set_flush_denormal(True)
            xx=np.stack(xs,axis=1);z=np.zeros((1,len(xs),128),np.float32)
            return self.session.run(['h0','h1'],dict(x=xx,s0=z,s1=z))
        future=self.pool.submit(recurrent)
        fs=np.stack([cnn_features(x,self.norm['mean'],self.norm['std']) for x in xs])
        with torch.no_grad():
            xx=torch.from_numpy(fs);h=torch.relu(self.cnn.embed(xx))
            for block,state in zip(self.cnn.blocks,self.cnn.initial(len(xs))):h,_=block(h,state)
            latent=self.cnn.final_norm(h)
            selected=[]
            for i,rows in enumerate(rowsets):
                selected.append((self.cnn.head(latent[i,rows])+self.cnn.skip(xx[i,rows])).numpy().copy())
        hh0,hh1=future.result();result=[]
        for i,(x,rows,tcn) in enumerate(zip(xs,rowsets,selected)):
            h0=hh0[rows,0,i];h1=hh1[rows,0,i]
            fixed=fixed_features_at(x,rows,self.legacy);gru=gru_readout(h1,fixed,self.head)
            raw=np.column_stack((gru,tcn))@self.stack['coef'].T+self.stack['bias']
            result.append((np.column_stack((h0,h1)).astype(np.float32),calibrate(raw,self.stack)))
        return result


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    import time,psutil
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();allowed=p.cpu_affinity()
    if 0 in allowed:p.cpu_affinity([0])
    reader=Reader('train');xs=[reader.read(g)[0] for g in range(20,24)]
    model=JointNet();old=Extractor();new=session(model.export_grus())
    single=[];expected=[]
    for x in xs:
        z=np.zeros((1,1,128),np.float32);t=time.perf_counter()
        expected.append(old.session.run(['h0','h1'],dict(x=x[:,None],s0=z,s1=z)));single.append(time.perf_counter()-t)
    timing={};errors={}
    for b in (2,4):
        xx=np.stack(xs[:b],axis=1);z=np.zeros((1,b,128),np.float32);t=time.perf_counter()
        actual=new.run(['h0','h1'],dict(x=xx,s0=z,s1=z));timing[str(b)]=time.perf_counter()-t
        err=max(float(abs(actual[k][:,0,i]-expected[i][k][:,0,0]).max()) for i in range(b) for k in (0,1));errors[str(b)]=err
        assert err<5e-5,err
    rows=[np.arange(99,20000,157,dtype=np.int64) for _ in xs]
    extractor=BatchedExtractor();batch=extractor.extract(xs,rows);forecasts=[];t=time.perf_counter()
    for x,rr,(h,b) in zip(xs,rows,batch):
        latent,base=old.extract(x,rr);forecasts.append(float(abs(base-b).max()));assert abs(base-b).max()<5e-5
        np.testing.assert_allclose(h,latent[:,:256],atol=5e-5,rtol=1e-5)
    t0=time.perf_counter();extractor.extract(xs,rows);full=time.perf_counter()-t0
    d=dict(single_gru_seconds=single,batch_gru_seconds=timing,max_gru_errors=errors,max_forecast_errors=forecasts,
           full_batch4_seconds=full,independent_zero_state_per_sequence=True,passed=True)
    (RUN/'batch_probe.json').write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True)
