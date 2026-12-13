"""Cache CNN selection inputs without fitting or inspecting selection labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from submission29.helpers.evaluate import *


def main():
    threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_flush_denormal(True)
    p=psutil.Process();p.cpu_affinity([v for v in (0,2,4,6,8,10) if v in p.cpu_affinity()])
    groups=[g for g in range(2,1873,4) if not (RUN/f'valid_cnn/{g:05d}.npz').exists()];start=time.perf_counter()
    for i,(g,d) in enumerate(stream(groups)):
        if (i+1)%64==0 or i+1==len(groups):event('cnn_selection_inputs',groups=i+1,total=len(groups),seconds=round(time.perf_counter()-start,1))
    event('cnn_selection_inputs_complete',new_sequences=len(groups))


if __name__=='__main__':main()
