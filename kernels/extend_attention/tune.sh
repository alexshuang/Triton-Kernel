#!/bin/sh

set -ex

gpu_label=`python ../../scripts/get_gpu_label.py`

export PYTHONPATH=/work/aiter:$PYTHONPATH
export TRITON_DUMP_DIR=$PWD/triton_dump_data_16k_128_128_fp8_disablegraph_601_latest_tritonx/$gpu_label
export TRITON_CACHE_DIR=$PWD/cache_$gpu_label

manifest=${1:-pt_manifest.txt}

hcutune_cli --compile-only --nproc 128 tune.py -f $manifest -o tune_$gpu_label
hcutune_cli --nproc 6 --devices 2,3,4,5,6,7 tune.py -f $manifest -o tune_$gpu_label
