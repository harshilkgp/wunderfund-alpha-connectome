"""Integer-grid version of the training-only interaction feature builder."""
import numpy as np
from numba import njit


@njit(inline='always')
def fill_extra(q):
    pos=922
    for j in range(52):
        diff=np.int32(q[96+j])-np.int32(q[148+j])
        q[pos]=diff
        q[pos+52]=abs(diff)
        pos+=1
    pos=1026
    for offset in (96,148):
        means=np.empty(6,np.float64)
        for group in range(6):
            first=offset+(11*group if group<4 else 44+4*(group-4))
            count=11 if group<4 else 4
            total=0.
            low=1e30
            high=-1e30
            for j in range(count):
                v=np.float64(q[first+j])/128
                total+=v
                low=min(low,v)
                high=max(high,v)
            mean=total/count
            var=0.
            for j in range(count):var+=(np.float64(q[first+j])/128-mean)**2
            means[group]=mean
            for v in (mean,np.sqrt(var/count),low,high):
                q[pos]=np.int16(np.rint(v*128))
                pos+=1
        for v in (means[0]-means[1],means[2]-means[3],
                  means[4]-means[5],(means[0]-means[1])*(means[2]-means[3])):
            q[pos]=np.int16(np.rint(v*128))
            pos+=1
