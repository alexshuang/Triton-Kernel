#!/bin/sh

#export PYTHONPATH=/work/aiter:$PYTHONPATH
#export TRITON_DUMP_DIR=$PWD/dump
export TRITON_CACHE_DIR=$PWD/cache

python -m triton.tools.launch --compile-only --nproc 128 tune.py
python -m triton.tools.launch --nproc 6 --devices 1,2,3,4,5,7 tune.py
