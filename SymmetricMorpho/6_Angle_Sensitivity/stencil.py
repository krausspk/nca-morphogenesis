"""Optional CUDA kernel for the archived four-neighbor perception stencil."""

import ctypes as C
from importlib.util import find_spec
from pathlib import Path

import torch


SOURCE = rb"""
extern "C" __global__ void perception(
  const float* h, const float* cosine, const float* sine, float* output, int count
) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int channel = i % 16;
  int cell = i / 16;
  int col = cell % 24, row = (cell / 24) % 24;
  float center = h[i];
  float east = h[i + (col == 23 ? -23 : 1) * 16];
  float west = h[i + (col == 0 ? 23 : -1) * 16];
  float north = h[i + (row == 0 ? 23 : -1) * 24 * 16];
  float south = h[i + (row == 23 ? -23 : 1) * 24 * 16];
  float gx = 0.5f * (east - west), gy = 0.5f * (north - south);
  float c = cosine[cell], s = sine[cell];
  int k = cell * 64 + channel;
  output[k] = center;
  output[k + 16] = 0.25f * ((east + west) + (north + south)) - center;
  output[k + 32] = c * gx + s * gy;
  output[k + 48] = c * gy - s * gx;
}
"""


def check(code):
  if code:
    raise RuntimeError(f"CUDA/NVRTC error code {code}")


class Stencil:
  def __init__(self):
    torch.cuda.init()
    package = find_spec("nvidia.cuda_nvrtc")
    lib = Path(next(iter(package.submodule_search_locations))) / "lib"
    compiler = C.CDLL(str(next(lib.glob("libnvrtc.so*"))))
    self.driver = C.CDLL("libcuda.so.1")
    program = C.c_void_p()
    check(compiler.nvrtcCreateProgram(C.byref(program), SOURCE, b"perception.cu", 0, None, None))
    major,minor = torch.cuda.get_device_capability()
    flags = (C.c_char_p * 2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false")
    status = compiler.nvrtcCompileProgram(program, len(flags), flags)
    size = C.c_size_t()
    if status:
      compiler.nvrtcGetProgramLogSize(program,C.byref(size))
      log = C.create_string_buffer(size.value)
      compiler.nvrtcGetProgramLog(program,log)
      raise RuntimeError(log.value.decode())
    check(compiler.nvrtcGetPTXSize(program,C.byref(size)))
    ptx = C.create_string_buffer(size.value)
    check(compiler.nvrtcGetPTX(program,ptx))
    check(compiler.nvrtcDestroyProgram(C.byref(program)))
    self.module = C.c_void_p()
    self.kernel = C.c_void_p()
    check(self.driver.cuModuleLoadData(C.byref(self.module),ptx))
    check(self.driver.cuModuleGetFunction(C.byref(self.kernel),self.module,b"perception"))

  def __call__(self,h,theta):
    co,si = theta.cos(),theta.sin()
    result = h.new_empty((*h.shape[:-1],64))
    values = [C.c_void_p(t.data_ptr()) for t in (h,co,si,result)] + [C.c_int(h.numel())]
    params = (C.c_void_p * len(values))(*(C.addressof(v) for v in values))
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    check(self.driver.cuLaunchKernel(self.kernel,(h.numel()+255)//256,1,1,256,1,1,0,stream,params,None))
    return result


class EquivalentStep:
  def __init__(self,model):
    self.model = model
    self.stencil = Stencil()

  def __call__(self,h,theta):
    import math

    delta = self.model.update(self.stencil(h,theta))
    return (4*((h+0.2*delta[..., :16])/4).tanh(),
            (theta+0.2*delta[...,16].tanh()).remainder(2*math.pi))
