"""CPU-only streaming callback for the validated refinement model."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import numpy as np
import onnxruntime as ort

class PredictionModel:
    def __init__(self):
        root=Path(__file__).resolve().parent
        options=ort.SessionOptions()
        options.intra_op_num_threads=options.inter_op_num_threads=1
        options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        options.add_session_config_entry('session.set_denormal_as_zero','1')
        self.session=ort.InferenceSession(str(root/'model.onnx'),options,providers=['CPUExecutionProvider'])
        self.projection=(np.load(root/'projection.npy') if
                         any(v.name=='extra_ema' for v in self.session.get_inputs()) else None)
        self.features=np.zeros((1,1,112),np.float32)
        self.output=np.empty((1,1,2),np.float32)
        shapes=[(1,1,128),(1,1,128),(2,1,112)]
        self.names=['hidden_0','hidden_1','ema']
        if self.projection is not None:
            shapes.append((3,1,16))
            self.names.append('extra_ema')
        self.states=[[np.zeros(shape,np.float32) for shape in shapes] for _ in range(2)]
        self.bindings=[]
        for side in range(2):
            binding=self.session.io_binding()
            binding.bind_cpu_input('features',self.features)
            for name,value in zip(self.names,self.states[side]): binding.bind_cpu_input(name,value)
            outputs=['prediction']+['next_'+name for name in self.names]
            for name,value in zip(outputs,[self.output]+self.states[1-side]):
                binding.bind_output(name,'cpu',0,np.float32,value.shape,value.ctypes.data)
            self.bindings.append(binding)
        self.seq=None
        self.step=-1
        self.side=0

    def predict(self,data_point):
        step=int(data_point.step_in_seq)
        x=np.asarray(data_point.state,dtype=np.float32).reshape(1,1,112)
        if data_point.seq_ix!=self.seq:
            if step!=0: raise ValueError('A new sequence must start at zero')
            self.seq=data_point.seq_ix
            self.step=-1
            self.side=0
            self.states[0][0].fill(0)
            self.states[0][1].fill(0)
            np.clip(x,-6,6,out=self.states[0][2])
            if self.projection is not None:
                self.states[0][3][:]=self.states[0][2][:1]@self.projection
        if step!=self.step+1: raise ValueError('Rows must arrive in sequence order')
        self.step=step
        self.features[:]=x
        self.session.run_with_iobinding(self.bindings[self.side])
        self.side=1-self.side
        return self.output.reshape(2).copy() if data_point.need_prediction else None
