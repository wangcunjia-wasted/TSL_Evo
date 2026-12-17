"""Parallel independent GRU8 controllers. One CUDA warp per (genotype, life)."""
import ctypes as C
import functools
from pathlib import Path
from probe import torch, np, tensor

# Host-bound, fixed source only. Matrix products before and after the recurrence
# stay in PyTorch. Gate order and candidate reset match torch.nn.GRU.
SRC = br"""
extern "C" __global__ void recurrent(const float *x, const float *p,
                                     float *out, int T, int L) {
    int row = blockIdx.x, lane = threadIdx.x;
    int g = row/L, j = lane % 24;
    const float *wh = p + g*1089 + 849 + j*8;
    float w[8];
    #pragma unroll
    for(int k=0;k<8;++k) w[k]=wh[k];
    float b = p[g*1089+1065+j], h=0.f;
    for(int t=0;t<T;++t){
        float u=x[(row*T+t)*24+j];
        float v=b;
        #pragma unroll
        for(int k=0;k<8;++k)
            v+=w[k]*__shfl_sync(0xffffffff,h,k);
        float a=u+v;
        float r=1.f/(1.f+expf(-__shfl_sync(0xffffffff,a,lane%8)));
        float z=1.f/(1.f+expf(-__shfl_sync(0xffffffff,a,lane%8+8)));
        float n=tanhf(__shfl_sync(0xffffffff,u+r*v,lane%8+16));
        h=(h-n)*z+n;
        if(lane<8) out[(row*T+t)*8+lane]=h;
    }
}
"""


@functools.lru_cache(None)
def kernel():
    lib=Path(torch.__file__).parent/'lib'
    rtc=C.CDLL(str(next(lib.glob('nvrtc64_*.dll'))))
    cu=C.WinDLL('nvcuda.dll')
    def ok(code):
        if code: raise RuntimeError(f'CUDA return code {code}')
    prog=C.c_void_p()
    ok(rtc.nvrtcCreateProgram(C.byref(prog),SRC,b'p4.cu',0,None,None))
    major,minor=torch.cuda.get_device_capability()
    opt=(C.c_char_p*1)(f'--gpu-architecture=compute_{major}{minor}'.encode())
    length=C.c_size_t()
    if rtc.nvrtcCompileProgram(prog,1,opt):
        rtc.nvrtcGetProgramLogSize(prog,C.byref(length))
        msg=C.create_string_buffer(length.value)
        rtc.nvrtcGetProgramLog(prog,msg)
        raise RuntimeError(msg.value)
    ok(rtc.nvrtcGetPTXSize(prog,C.byref(length)))
    code=C.create_string_buffer(length.value)
    ok(rtc.nvrtcGetPTX(prog,code))
    ok(rtc.nvrtcDestroyProgram(C.byref(prog)))
    mod,func=C.c_void_p(),C.c_void_p()
    ok(cu.cuModuleLoadData(C.byref(mod),code))
    ok(cu.cuModuleGetFunction(C.byref(func),mod,b'recurrent'))
    def launch(x,p,out,t,l):
        args=[C.c_void_p(a.data_ptr()) for a in (x,p,out)]+[C.c_int(t),C.c_int(l)]
        ptr=(C.c_void_p*5)(*(C.addressof(a) for a in args))
        stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
        ok(cu.cuLaunchKernel(func,len(p)*l,1,1,32,1,1,0,stream,ptr,None))
    return launch


def reference(p,h):
    out=[]
    for one in p:
        y,_=torch._VF.gru(h, h.new_zeros(1,len(h),8),
                          [one[273:849].view(24,24),one[849:1041].view(24,8),
                           one[1041:1065],one[1065:]],True,1,0.,False,False,True)
        out.append(y)
    return torch.stack(out)


@torch.inference_mode()
def forward(g,h,slow=False):
    # 209 common head, 64 memory connections, 816 recurrent parameters.
    p=tensor(g).contiguous()
    n,l,t=len(g),len(h),h.size(1)
    if p.shape!=(n,1089) or h.shape!=(l,t,24) or h.dtype!=torch.float32 or h.device!=p.device:
        raise ValueError('invalid shape, dtype or device')
    x=h.reshape(1,l*t,24).expand(n,-1,-1)
    if p.is_cuda and not slow:
        u=(x@p[:,273:849].reshape(n,24,24).mT+p[:,None,1041:1065]).contiguous()
        m=h.new_empty(n,l,t,8)
        kernel()(u,p,m,t,l)
    else:
        m=reference(p,h)
    y=x@p[:,:192].reshape(n,8,24).mT+p[:,None,192:200]
    y+=m.reshape(n,l*t,8)@p[:,209:273].reshape(n,8,8).mT
    score=(y.tanh()*p[:,None,200:208]).sum(-1)+p[:,208,None]
    return score.reshape(n,l,t),m

