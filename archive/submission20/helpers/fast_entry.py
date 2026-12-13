"""Direct C entry to an owned jitclass, avoiding per-row Python dispatch."""
import ctypes
import numpy as np
from numba import cfunc,carray,types,typeof
from numba.core import cgutils
from numba.core.extending import intrinsic
from numba.core.typing.templates import signature
from numba.experimental.jitclass import _box
_CALLBACKS={}


def bind(kernel):
    instance_type=typeof(kernel)
    if instance_type not in _CALLBACKS:
        @intrinsic
        def recover(typingctx,meminfo,dataptr):
            sig=signature(instance_type,meminfo,dataptr)
            def codegen(context,builder,sig,args):
                inst=cgutils.create_struct_proxy(instance_type)(context,builder)
                inst.meminfo=builder.inttoptr(args[0],inst.meminfo.type)
                inst.data=builder.inttoptr(args[1],inst.data.type)
                value=inst._getvalue();context.nrt.incref(builder,instance_type,value)
                return value
            return sig,codegen
        @cfunc(types.int32(types.CPointer(types.float32),types.int64,types.CPointer(types.uintp)))
        def callback(pointer,step,context):
            instance=recover(context[0],context[1]);row=carray(pointer,(112,));instance.advance(row,step);return 1
        _CALLBACKS[instance_type]=callback
    callback=_CALLBACKS[instance_type]
    direct=ctypes.CFUNCTYPE(ctypes.c_int32,ctypes.c_void_p,ctypes.c_int64,ctypes.c_void_p)(callback.address)
    context=np.asarray([_box.box_get_meminfoptr(kernel),_box.box_get_dataptr(kernel)],dtype=np.uintp)
    # The caller retains kernel, callback and this context for the entire model
    # lifetime. recover's temporary native reference is balanced by NRT cleanup.
    return callback,direct,context,int(context.ctypes.data)
