import torch
import tritonx
from tritonx import get_dump_output_dir
from aiter.ops.triton.extend_attention import extend_attention_fwd


def ref_fn(META):
    import os
    fpath = os.path.join(get_dump_output_dir(), os.path.basename(META['input_file']))
    obj = torch.load(fpath, map_location="cpu")
    assert torch.allclose(META['o_extend'].to('cpu'), obj['outputs']['o_extend'], atol=1e-3, rtol=1e-2), \
        "Output mismatch between reference and replayed function"


fn = tritonx.replay_inputs(extend_attention_fwd) 

# # dump outputs
# fn.replay_all(cache_results='o_extend')

# ref
fn.replay_all(ref_fn=ref_fn)

# benchmark
fn.benchmark(save_path="./output")
