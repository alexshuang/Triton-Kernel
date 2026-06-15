#!/bin/sh

set -ex

gpu_label=`python ../../scripts/get_gpu_label.py`

export PYTHONPATH=/work/aiter:$PYTHONPATH
export TRITON_DUMP_DIR=$PWD/triton_dump_data_16k_128_128_fp8_disablegraph_601_latest_tritonx/$gpu_label
export TRITON_CACHE_DIR=$PWD/cache_$gpu_label

python run.py -o perf_$gpu_label
