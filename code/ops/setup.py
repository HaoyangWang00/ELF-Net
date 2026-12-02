from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
HERE = Path(__file__).resolve().parent
setup(name="elf-net-ops", version="1.0.0", ext_modules=[CUDAExtension("BpOps", [str(HERE/"bp_cuda.cpp"), str(HERE/"bp_cuda_kernel.cu")], extra_compile_args={"cxx":["-O2"],"nvcc":["-O3"]})], cmdclass={"build_ext":BuildExtension.with_options(use_ninja=False)})
