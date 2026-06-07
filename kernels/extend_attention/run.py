import torch
import tritonx
from tritonx import get_dump_output_dir
from aiter.ops.triton.extend_attention import extend_attention_fwd


def ref_fn(META):
    import os
    fpath = os.path.join(get_dump_output_dir(), os.path.basename(META['input_file']))
    obj = torch.load(fpath, map_location="cpu")
    assert torch.allclose(META['o_extend'].to('cpu'), obj['outputs']['o_extend'], atol=1e-2, rtol=1e-2), \
        "Output mismatch between reference and replayed function"


# ############################################
# If there are dump by the old version of tritonx, re-dump them first.
# ############################################
# fn = tritonx.dump_inputs(overwrite=True)(extend_attention_fwd)
# fn = tritonx.replay_inputs(fn)
# fn.replay_all()

# ############################################
# Dump ouputs as reference results
# ############################################
# fn = tritonx.replay_inputs(extend_attention_fwd)
# fn.cache_results('o_extend')

# ############################################
# Replay and validation
# ############################################
fn = tritonx.replay_inputs(extend_attention_fwd)
fn.replay_all(ref_fn=ref_fn)

# ############################################
# Benchmark
# ############################################
print("Benchmarking...")
fn = tritonx.replay_inputs(extend_attention_fwd)
fn.benchmark(save_path="./output")
