"""Average a few late original-train checkpoints without another inference model."""
from pathlib import Path
import os,sys,time,json,io,argparse
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/v8_tcn'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'


def shared_read(path):
    # The trainer atomically replaces checkpoint.pt. Explicit delete sharing
    # keeps the Windows reader from briefly blocking that authorized rename.
    if sys.platform!='win32':return path.read_bytes()
    import ctypes,msvcrt
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    create=kernel.CreateFileW
    create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    create.restype=wintypes.HANDLE
    handle=create(str(path),0x80000000,1|2|4,None,3,0x08000080,None)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    try:fd=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
    except Exception:
        kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle(handle);raise
    with os.fdopen(fd,'rb') as stream:return stream.read()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reader-check',action='store_true');args=parser.parse_args()
    if args.reader_check:
        import zipfile,hashlib
        blob=shared_read(RUN/'checkpoint.pt')
        with zipfile.ZipFile(io.BytesIO(blob)) as z:assert z.testzip() is None
        print(json.dumps(dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),atomic_reader='passed')),flush=True);return
    path=RUN/'late_average.pt';samples=[];sums=None;torch=None
    thresholds=[17408,17920,18432,18944,19092]
    print(json.dumps(dict(phase='waiting_for_late_original_train_checkpoints',thresholds=thresholds)),flush=True)
    while True:
        try:progress=json.loads((RUN/'status.json').read_text())['sequence_epochs']
        except (OSError,json.JSONDecodeError):time.sleep(1);continue
        if not thresholds or progress>=thresholds[0]:
            if torch is None:
                import torch
                torch.set_num_threads(1)
                if path.exists():
                    previous=torch.load(path,map_location='cpu',weights_only=False)
                    if previous['finished']:return
                    sums=previous['sums'];samples=previous['samples']
                    thresholds=[n for n in thresholds if n>max(samples,default=-1)]
            current=torch.load(io.BytesIO(shared_read(RUN/'checkpoint.pt')),map_location='cpu',weights_only=False)
            n=current['sequence_epochs']
            if n not in samples:
                if sums is None:sums={k:v.to(torch.float64).clone() for k,v in current['model'].items()}
                else:
                    for k,v in current['model'].items():sums[k].add_(v)
                samples.append(n)
            thresholds=[t for t in thresholds if t>n]
            finished=n>=19092
            averaged={k:(v/len(samples)).to(torch.float32) for k,v in sums.items()}
            state=dict(model=averaged,sums=sums,samples=samples,finished=finished,
                       rule='Uniform parameter average of late full-sequence, original-train-only model checkpoints; one deployed TCN')
            tmp=path.with_name('late_average.tmp.pt');torch.save(state,tmp)
            for attempt in range(10):
                try:os.replace(tmp,path);break
                except PermissionError:
                    if attempt==9:raise
                    time.sleep(.2)
            event=dict(phase='finished' if finished else 'averaging',samples=samples,finished=finished)
            (RUN/'late_average_status.json').write_text(json.dumps(event,indent=2));print(json.dumps(event),flush=True)
            if finished:return
            del current,averaged,state
        time.sleep(10)


if __name__=='__main__':main()
