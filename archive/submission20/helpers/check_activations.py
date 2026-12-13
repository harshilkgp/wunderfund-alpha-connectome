"""Dense-grid absolute-error and scalar-loop timing check."""
from pathlib import Path
import sys,time,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from numba import njit
from submission20.helpers.fast_activations import fast_sigmoid,fast_tanh


@njit(fastmath={'contract','reassoc'})
def evaluate(x):
    s=np.empty_like(x);t=np.empty_like(x)
    for i in range(len(x)):s[i]=fast_sigmoid(x[i]);t[i]=fast_tanh(x[i])
    return s,t


x=np.r_[np.linspace(-100,100,1000001),np.linspace(-1,1,200001),0.,17.,-80.,10.,-10.].astype(np.float32)
s,t=evaluate(x);truth=1/(1+np.exp(-x.astype(np.float64)));sigmoid_error=float(abs(s-truth).max());tanh_error=float(abs(t-np.tanh(x.astype(np.float64))).max())
assert np.isfinite(s).all() and np.isfinite(t).all();assert sigmoid_error<3e-7,sigmoid_error;assert tanh_error<3e-7,tanh_error
start=time.perf_counter();evaluate(x);elapsed=time.perf_counter()-start
result=dict(points=len(x),sigmoid_max_absolute_error=sigmoid_error,tanh_max_absolute_error=tanh_error,seconds=elapsed,scope='Maximum error on the tested dense input grid; full recurrent stream parity is required separately')
p=Path(__file__).resolve().parents[2]/'runs/v20_distilled/activation_error_check.json';p.write_text(json.dumps(result,indent=2));print(json.dumps(result))
