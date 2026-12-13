"""Exact int8-weight/int16-input dot products with int32 accumulation.

LLVM intrinsic definitions: llvm-project/llvm/include/llvm/IR/IntrinsicsX86.td.
AVX2 is selected only when present; SSE2 and generic scalar fallbacks remain.
"""
import platform
import numpy as np
from numba import njit,types
from numba.core import cgutils
from numba.extending import intrinsic
from llvmlite import ir,binding
_X86=platform.machine().lower() in ('amd64','x86_64','x64')
_AVX2=_X86 and bool(binding.get_host_cpu_features().get('avx2',False))
LANES=16 if _AVX2 else 8


@intrinsic
def simd_dot(typingctx,weights,values,start,width):
    if not (isinstance(weights,types.Array) and weights.dtype==types.int8 and weights.ndim==1):raise TypeError('Flat int8 weights required')
    if not (isinstance(values,types.Array) and values.dtype==types.int16 and values.ndim==1):raise TypeError('Flat int16 values required')
    def codegen(context,builder,sig,args):
        wa=context.make_array(sig.args[0])(context,builder,value=args[0]);qa=context.make_array(sig.args[1])(context,builder,value=args[1])
        v8=ir.VectorType(ir.IntType(8),LANES);v16=ir.VectorType(ir.IntType(16),LANES);v32=ir.VectorType(ir.IntType(32),LANES//2)
        name='llvm.x86.avx2.pmadd.wd' if _AVX2 else 'llvm.x86.sse2.pmadd.wd'
        fn=cgutils.get_or_insert_function(builder.module,ir.FunctionType(v32,[v16,v16]),name)
        accumulator=cgutils.alloca_once(builder,v32);builder.store(ir.Constant(v32,None),accumulator)
        step=ir.Constant(args[3].type,LANES);count=builder.udiv(args[3],step)
        with cgutils.for_range(builder,count) as loop:
            offset=builder.mul(loop.index,step)
            wp=builder.gep(wa.data,[builder.add(args[2],offset)]);qp=builder.gep(qa.data,[offset])
            w=builder.load(builder.bitcast(wp,v8.as_pointer()),align=1);q=builder.load(builder.bitcast(qp,v16.as_pointer()),align=1)
            products=builder.call(fn,[builder.sext(w,v16),q]);builder.store(builder.add(builder.load(accumulator),products),accumulator)
        result=builder.load(accumulator);total=ir.Constant(ir.IntType(32),0)
        for j in range(LANES//2):total=builder.add(total,builder.extract_element(result,ir.Constant(ir.IntType(32),j)))
        return total
    return types.int32(weights,values,start,width),codegen


@njit(inline='always')
def scalar_dot(weights,values,start,width):
    total=np.int32(0)
    for j in range(width):total=np.int32(total+np.int32(weights[start+j])*np.int32(values[j]))
    return total


dot_i8_i16=simd_dot if _X86 else scalar_dot
