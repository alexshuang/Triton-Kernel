#!/bin/sh

#export PYTHONPATH=/work/aiter:$PYTHONPATH
#export TRITON_DUMP_DIR=$PWD/dump
export TRITON_CACHE_DIR=$PWD/cache

python run.py
