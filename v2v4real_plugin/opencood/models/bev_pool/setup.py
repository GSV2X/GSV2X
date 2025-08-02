import os
import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, include_paths, library_paths

def make_cuda_ext(name, module, sources, sources_cuda=[], extra_args=[], extra_include_path=[]):
    define_macros = []
    extra_compile_args = {"cxx": [] + extra_args}

    if torch.cuda.is_available() or os.getenv("FORCE_CUDA", "0") == "1":
        define_macros += [("WITH_CUDA", None)]
        extension = CUDAExtension
        extra_compile_args["nvcc"] = extra_args + [
            "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__",
            "-D__CUDA_NO_HALF2_OPERATORS__",
            "-gencode=arch=compute_86,code=sm_86",  # 根据你的 GPU 架构调整
        ]
        sources += sources_cuda
    else:
        print("Compiling {} without CUDA".format(name))
        extension = CUDAExtension

    # 添加 PyTorch 的 include 和 library 路径
    extra_include_path += include_paths()
    library_dirs = library_paths()

    return extension(
        name="{}.{}".format(module, name),
        sources=[os.path.join(*module.split("."), p) for p in sources],
        include_dirs=extra_include_path,  # 添加 include 路径
        library_dirs=library_dirs,        # 添加 library 路径
        define_macros=define_macros,
        extra_compile_args=extra_compile_args,
    )

if __name__ == "__main__":
    setup(
        name="bev_pool_ext",
        ext_modules=[
            make_cuda_ext(
                name="bev_pool_ext",
                module=".",  # 模块路径
                sources=[
                    "src/bev_pool.cpp",  # C++ 源文件
                ],
                sources_cuda=[
                    "src/bev_pool_cuda.cu",  # CUDA 源文件
                ],
            ),
        ],
        cmdclass={"build_ext": BuildExtension},
        zip_safe=False,
    )