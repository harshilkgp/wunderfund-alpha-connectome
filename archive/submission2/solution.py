"""Streaming CPU inference for the fused GRU + temporal readout model."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry('session.intra_op.allow_spinning','0')
        opts.add_session_config_entry('session.set_denormal_as_zero','1')
        self.session=ort.InferenceSession(str(Path(__file__).resolve().parent/'model.onnx'),
                                          opts,providers=['CPUExecutionProvider'])
        self.seq=None
        self.step=-1
        self.features=np.zeros((1,1,112),np.float32)
        self.output=np.empty((1,1,2),np.float32)
        # Ping-pong buffers avoid allocating recurrent state on every row.
        self.states=[[np.zeros(shape,np.float32) for shape in ((1,1,128),(1,1,128),(2,1,112))]
                     for _ in range(2)]
        self.bindings=[]
        self.side=0
        for side in range(2):
            binding=self.session.io_binding()
            binding.bind_cpu_input('features',self.features)
            for name,value in zip(['hidden_0','hidden_1','ema'],self.states[side]):
                binding.bind_cpu_input(name,value)
            names=['prediction','next_hidden_0','next_hidden_1','next_ema']
            for name,value in zip(names,[self.output]+self.states[1-side]):
                binding.bind_output(name,'cpu',0,np.float32,value.shape,value.ctypes.data)
            self.bindings.append(binding)

    def predict(self,data_point):
        step=int(data_point.step_in_seq)
        x=np.asarray(data_point.state,dtype=np.float32).reshape(1,1,112)
        if data_point.seq_ix!=self.seq:
            if step!=0:
                raise ValueError('A new sequence must begin at zero')
            self.seq=data_point.seq_ix
            self.step=-1
            self.side=0
            self.states[0][0].fill(0)
            self.states[0][1].fill(0)
            np.clip(x,-6,6,out=self.states[0][2])
        if step!=self.step+1:
            raise ValueError('Rows must be processed in order')
        self.step=step
        self.features[:]=x
        self.session.run_with_iobinding(self.bindings[self.side])
        self.side=1-self.side
        return self.output.reshape(2).copy() if data_point.need_prediction else None
