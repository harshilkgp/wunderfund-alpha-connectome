"""Isolated CPU-kernel candidates for the existing submission6 model."""
from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parents[2]
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, importlib.util, json, time
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

RUN = ROOT/'runs/v7_runtime'
NAMES = ('w0','r0','b0','w1','r1','b1','base_w','base_b','projection','coef',
         'head0','bias0','head1','bias1','head2','bias2','powers','scales')

@njit
def gru_buffered(x,h,w,r,b,input_buffer,a,q):
    np.dot(w,x,a)
    np.dot(r,h,q)
    for i in range(128):
        z=np.float32(1)/(np.float32(1)+np.exp(-(a[i]+b[i]+q[i]+b[384+i])))
        reset=np.float32(1)/(np.float32(1)+np.exp(-(a[128+i]+b[128+i]+q[128+i]+b[512+i])))
        candidate=np.tanh(a[256+i]+b[256+i]+reset*(q[256+i]+b[640+i]))
        value=(np.float32(1)-z)*candidate+z*h[i]
        h[i]=np.float32(0) if abs(value)<np.float32(1e-30) else value

@njit
def gru_fused(x,h,w,r,b,input_buffer,a,q):
    n=len(x)
    input_buffer[:n]=x
    input_buffer[n:]=h
    np.dot(w,input_buffer,a)
    for i in range(128):
        z=np.float32(1)/(np.float32(1)+np.exp(-(a[i]+b[i]+b[384+i])))
        reset=np.float32(1)/(np.float32(1)+np.exp(-(a[128+i]+b[128+i]+b[512+i])))
        candidate=np.tanh(a[256+i]+b[256+i]+reset*(a[384+i]+b[640+i]))
        value=(np.float32(1)-z)*candidate+z*h[i]
        h[i]=np.float32(0) if abs(value)<np.float32(1e-30) else value

def make_advance(gru_kernel):
    @njit
    def advance(x,h0,h1,ema,extra,readout_ema,previous,f,output,
                input0,input1,a0,a1,q0,q1,base,projected,l0,l1,value,
                w0,r0,b0,w1,r1,b1,base_w,base_b,projection,coef,
                head0,bias0,head1,bias1,head2,bias2,powers,scales):
        gru_kernel(x,h0,w0,r0,b0,input0,a0,q0)
        gru_kernel(h0,h1,w1,r1,b1,input1,a1,q1)
        np.dot(base_w,h1,base)
        base+=base_b
        f[0]=1
        for j in range(112):
            clipped=min(max(x[j],np.float32(-6)),np.float32(6))
            f[1+j]=clipped
            ema[0,j]+=np.float32(2/33)*(clipped-ema[0,j])
            ema[1,j]+=np.float32(2/513)*(clipped-ema[1,j])
            f[241+j]=clipped-ema[0,j]
            f[353+j]=clipped-ema[1,j]
        f[113:241]=h1
        for j in range(8):
            a=f[105+j]
            f[465+j]=a < -5
            f[473+j]=a*a
            f[481+2*j]=a*base[0]
            f[482+2*j]=a*base[1]
        for j in range(128):
            f[497+j]=h1[j]*h1[j]
            f[673+j]=h0[j]
            f[801+j]=h0[j]*h0[j]
        np.dot(projection,f[1:113],projected)
        for s in range(3):
            alpha=np.float32(2/(9 if s==0 else 129 if s==1 else 2049))
            for j in range(16):
                extra[s,j]+=alpha*(projected[j]-extra[s,j])
                f[625+16*s+j]=projected[j]-extra[s,j]
        np.dot(head0,f[:673],l0)
        for j in range(len(l0)):
            l0[j]=max(l0[j]+bias0[j],np.float32(0))
        np.dot(head1,l0,l1)
        for j in range(len(l1)):
            l1[j]=max(l1[j]+bias1[j],np.float32(0))
        np.dot(coef,f,value)
        correction=head2@l1
        for k in range(2):
            value[k]+=correction[k]+bias2[k]
            value[k]+=projected[16+k]-previous[k]
            previous[k]=projected[16+k]
            for s in range(3):
                alpha=2/(9 if s==0 else 129 if s==1 else 2049)
                projected_value=projected[18+2*s+k]
                readout_ema[s,k]+=alpha*(projected_value-readout_ema[s,k])
                value[k]+=projected_value-np.float32(readout_ema[s,k])
            output[k]=scales[k]*np.sign(value[k])*np.abs(value[k])**powers[k]
    return advance

ADVANCE_BUFFERED=make_advance(gru_buffered)
ADVANCE_FUSED=make_advance(gru_fused)

def fused_matrix(w,r):
    n=w.shape[1]
    a=np.zeros((512,n+128),np.float32)
    a[:256,:n]=w[:256]
    a[:256,n:]=r[:256]
    a[256:384,:n]=w[256:]
    a[384:,n:]=r[256:]
    return a

class Candidate:
    def __init__(self,variant='buffered',layout='C'):
        self.variant=variant
        with np.load(ROOT/'submission6/weights.npz') as z:
            self.weights=[np.ascontiguousarray(z[name]) for name in NAMES]
        if variant=='fused':
            self.weights[0]=fused_matrix(self.weights[0],self.weights[1])
            self.weights[3]=fused_matrix(self.weights[3],self.weights[4])
        if layout=='F':
            self.weights=[np.asfortranarray(w) if w.ndim==2 else w for w in self.weights]
        self.weights=tuple(self.weights)
        self.advance=ADVANCE_FUSED if variant=='fused' else ADVANCE_BUFFERED
        self.h0=np.zeros(128,np.float32)
        self.h1=np.zeros(128,np.float32)
        self.ema=np.zeros((2,112),np.float32)
        self.extra=np.zeros((3,16),np.float32)
        self.readout_ema=np.zeros((3,2),np.float64)
        self.previous=np.zeros(2,np.float32)
        self.f=np.zeros(929,np.float32)
        self.output=np.zeros(2,np.float32)
        n=512 if variant=='fused' else 384
        self.buffers=(np.zeros(240,np.float32),np.zeros(256,np.float32),
                      np.zeros(n,np.float32),np.zeros(n,np.float32),
                      np.zeros(384,np.float32),np.zeros(384,np.float32),
                      np.zeros(2,np.float32),np.zeros(24,np.float32),
                      np.zeros(64,np.float32),np.zeros(32,np.float32),np.zeros(2,np.float32))
        self.seq=None
        self.step=-1

    def predict(self,point):
        step=int(point.step_in_seq)
        x=np.asarray(point.state,dtype=np.float32)
        if x.shape!=(112,):raise ValueError('Expected 112 features')
        if point.seq_ix!=self.seq:
            if step!=0:raise ValueError('A new sequence must start at zero')
            self.seq=point.seq_ix;self.step=-1
            self.h0.fill(0);self.h1.fill(0);self.ema[:]=np.clip(x,-6,6)
            initial=self.weights[8]@self.ema[0]
            self.extra[:]=initial[:16];self.previous[:]=initial[16:18]
            self.readout_ema[:]=initial[18:].reshape(3,2)
        if step!=self.step+1:raise ValueError('Rows must arrive in sequence order')
        self.step=step
        self.advance(x,self.h0,self.h1,self.ema,self.extra,self.readout_ema,self.previous,self.f,self.output,
                     *self.buffers,*self.weights)
        return self.output.copy() if point.need_prediction else None

def reference():
    sys.path.insert(0,str(ROOT/'submission6'))
    spec=importlib.util.spec_from_file_location('runtime_reference',ROOT/'submission6/solution.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.PredictionModel()

class Point:
    __slots__=('seq_ix','step_in_seq','need_prediction','state')
    def __init__(self,seq_ix,step,state):
        self.seq_ix=seq_ix;self.step_in_seq=step;self.need_prediction=step>=99;self.state=state

def cache():
    import pyarrow.parquet as pq
    names=[f'i{i}_{g}{j}' for i in range(2) for g,n in [('p',22),('v',22),('dp',4),('dv',4)] for j in range(n)]
    names+=[f'a{i}' for i in range(8)]
    tab=pq.ParquetFile(ROOT/'datasets/valid.parquet').read_row_group(0,columns=names,use_threads=False)
    x=np.column_stack([tab[n].to_numpy() for n in names]).astype(np.float32)
    RUN.mkdir(parents=True,exist_ok=True)
    np.save(RUN/'first_sequence.npy',x)

def main(args):
    threadpool_limits(1)
    RUN.mkdir(parents=True,exist_ok=True)
    if args.action=='cache':cache();return
    x=np.load(RUN/'first_sequence.npy')[:args.rows]
    names=['reference','buffered_C','buffered_F','fused_C','fused_F']
    if args.variants:names=args.variants.split(',')
    from runtime_buffered import PredictionModel as BufferedModel
    models={name:reference() if name=='reference' else
            BufferedModel(ROOT/'submission6/weights.npz') if name=='standalone' else
            Candidate(*name.split('_')) for name in names}
    for model in models.values():model.predict(Point(-1,0,x[0]))
    reference_predictions=None;results={};timings={name:[] for name in names};first_predictions={}
    for rep in range(args.repeats):
        order=names if rep%2==0 else names[::-1]
        for name in order:
            p=np.empty((len(x),2),np.float32);model=models[name]
            start=time.perf_counter()
            for step,row in enumerate(x):
                y=model.predict(Point(rep+100,step,row))
                if step<99 and y is not None:raise AssertionError('Warm-up returned a prediction')
                p[step]=np.nan if y is None else y
            elapsed=time.perf_counter()-start
            timings[name].append(elapsed/len(x)*1e6)
            if reference_predictions is None and name=='reference':reference_predictions=p
            error=float(np.max(np.abs(p[99:]-reference_predictions[99:]))) if reference_predictions is not None else None
            if name not in first_predictions:first_predictions[name]=p.copy()
            deterministic=bool(np.array_equal(p[99:],first_predictions[name][99:]))
            results[name]={'max_abs_difference':error,'finite':bool(np.isfinite(p[99:]).all()),
                           'deterministic_after_reset':deterministic,'warmup_returned_none':True}
            print(json.dumps({'variant':name,'repeat':rep,'us_per_row':timings[name][-1],'max_difference':error}),flush=True)
    report={'rows':len(x),'repeats':args.repeats,'results':results,'timings_us_per_row':timings,
            'median_us_per_row':{name:float(np.median(t)) for name,t in timings.items()},
            'limitation':'Paired Windows callback timing while other work may use CPU; excludes compilation, dataset loading and scorer overhead. Not a platform runtime guarantee.'}
    (RUN/(args.output or f'comparison_{args.rows}.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['cache','benchmark'])
    parser.add_argument('--rows',type=int,default=1000);parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--variants',default='')
    parser.add_argument('--output',default='')
    main(parser.parse_args())
