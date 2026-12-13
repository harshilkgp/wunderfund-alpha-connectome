"""Check exact reuse of old fitting rows and normalization."""
from common import *


if __name__=='__main__':
    setup(2)
    c={k:np.load(CACHE/f'{k}.npy',mmap_mode='r') for k in ('q','y','source','reference')}
    old={k:np.load(OLD_CACHE/f'{k}.npy',mmap_mode='r') for k in ('q','y','source')}
    n=1221888
    ix=np.arange(0,n,4,dtype=np.int64)
    for a in range(0,len(ix),8192):
        ii=ix[a:a+8192]
        for k in ('q','y'):np.testing.assert_array_equal(c[k][ii],old[k][a:a+len(ii)])
        np.testing.assert_array_equal(c['source'][ii]*4,old['source'][a:a+len(ii)])
    for a in range(n,len(c['q']),8192):
        b=min(a+8192,len(c['q']));oa=305472+a-n;ob=oa+b-a
        for k in ('q','y','source'):np.testing.assert_array_equal(c[k][a:b],old[k][oa:ob])
    mean,std,_=fixed()
    with np.load(ROOT/'submission42/neural_weights.npz') as z:
        np.testing.assert_array_equal(z['mean'],mean);np.testing.assert_array_equal(z['std'],std)
    known=np.load(ROOT/'runs/v43_47_batch/fit_reference42.npy',mmap_mode='r')
    error=0.
    for a in range(0,len(ix),8192):
        ii=ix[a:a+8192];error=max(error,float(abs(c['reference'][ii]-known[a:a+len(ii)]).max()))
    # Different batch sizes/BLAS reduction schedules can move one float32 ULP.
    # This tolerance is below the existing independent conversion tolerance.
    assert error<1e-6,error
    value=dict(rows=len(c['q']),old_original_subset='bitexact',dense_rows='bitexact',normalization='bitexact',
        reference42_max_error=error,source_weights='Four times the original coverage at the same aggregate weight')
    write(RUN/'cache_verification.json',value);event('cache_verified',**value)
    close(c);close(old);known._mmap.close()
