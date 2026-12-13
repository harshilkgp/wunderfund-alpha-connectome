"""CPU submission: fixed GRU encoder plus learned causal temporal readout."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        root = Path(__file__).resolve().parent
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.session = ort.InferenceSession(str(root/'encoder.onnx'), opts,
                                            providers=['CPUExecutionProvider'])
        self.coef = np.load(root/'readout.npy', allow_pickle=False)
        self.hidden_0 = np.zeros((1,1,128), np.float32)
        self.hidden_1 = np.zeros((1,1,128), np.float32)
        self.seq = None
        self.step = -1
        self.ema_fast = np.zeros(112, np.float64)
        self.ema_slow = np.zeros(112, np.float64)
        self.f = np.ones(625, np.float32)
        self.clipped = np.empty(112,np.float32)

    def predict(self, data_point):
        step = int(data_point.step_in_seq)
        new = data_point.seq_ix != self.seq
        if new:
            if step != 0:
                raise ValueError('A new sequence must start at step zero')
            self.seq = data_point.seq_ix
            self.step = -1
            self.hidden_0.fill(0)
            self.hidden_1.fill(0)
        if step != self.step+1:
            raise ValueError('Rows must arrive in sequence order')
        self.step = step
        x = np.asarray(data_point.state, dtype=np.float32)
        if x.shape != (112,) or not np.isfinite(x).all():
            raise ValueError('Expected 112 finite input features')
        base,h0,h1 = self.session.run(None, {
            'features':x.reshape(1,1,112),'hidden_0':self.hidden_0,'hidden_1':self.hidden_1})
        self.hidden_0,self.hidden_1 = h0,h1
        np.clip(x,-6,6,out=self.clipped)
        if new:
            self.ema_fast[:] = self.clipped
            self.ema_slow[:] = self.clipped
        else:
            self.ema_fast += (2/33)*(self.clipped-self.ema_fast)
            self.ema_slow += (2/513)*(self.clipped-self.ema_slow)
        if not data_point.need_prediction:
            return None
        h = h1.reshape(128)
        a = self.clipped[104:112]
        self.f[1:113] = self.clipped
        self.f[113:241] = h
        self.f[241:353] = self.clipped-self.ema_fast
        self.f[353:465] = self.clipped-self.ema_slow
        self.f[465:473] = a < -5
        self.f[473:481] = a*a
        self.f[481:497] = (a[:,None]*base.reshape(1,2)).reshape(16)
        self.f[497:625] = h*h
        return np.asarray(self.f @ self.coef, dtype=np.float32)
