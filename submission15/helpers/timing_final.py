"""Final serial runtime check after all training/audit workers have exited."""
from core import *
from deploy import benchmark
from threadpoolctl import threadpool_limits


if __name__=='__main__':
    threadpool_limits(limits=1,user_api='blas');torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(False)
    x,_,_=Reader('valid').read(101);report=benchmark(ROOT/'submission15',x)
    (RUN/'runtime_serial_final.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
