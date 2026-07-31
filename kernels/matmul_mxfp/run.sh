#!/bin/sh

#export TRITON_OVERRIDE_ARCH=gfx92a
export TRITON_CACHE_DIR=cache

export TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/
export LD_LIBRARY_PATH=/opt/rocm/pmd:$LD_LIBRARY_PATH
#export GPU_CHIP="yy"
export GPU_CHIP="sb"
export PMD_PATH=/opt/rocm/pmd
export GPU_DFLAGS="['StatLog', 'IT']"
#export GPU_OUT=$PWD/model_out

#export TRITON_ENABLE_LLVM_DEBUG=1
#export TRITON_LLVM_DEBUG_ONLY="tritonamdgpu-accelerate-matmul"
#export TRITON_LLVM_DEBUG_ONLY="convert-lib-device-to-llvm"

export MLIR_ENABLE_DUMP=1
export AMDGCN_USE_BUFFER_OPS=1

rm -f /opt/rocm/llvm
ln -s /opt/dtk/aillvm /opt/rocm/llvm
rm -rf dump $TRITON_CACHE_DIR m5out t.log

#pytest -s fp4_test_extend.py 2>&1 | tee t.log
# pytest -s matmul-mxfp.py 2>&1 | tee t.log
#pytest -s matmul-scale-mxfp.py 2>&1 | tee t.log
pytest -s matmul-scale-mxfp2.py 2>&1 | tee t.log
#pytest -s ../triton/third_party/hcu/test/mls-dot-scaled-test.py 2>&1 | tee t.log
# pytest -s mls-unit-test-f8f6f4.py 2>&1 | tee t.log
python ../../scripts/split_ir_from_log.py t.log -o dump
echo "done"
