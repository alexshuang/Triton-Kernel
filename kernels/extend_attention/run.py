import os
import torch
import tritonx
from tritonx import get_dump_output_dir
from aiter.ops.triton.extend_attention import extend_attention_fwd
from perf import get_flops, get_bytes
from argparse import ArgumentParser


def ref_fn(META):
    import os
    fpath = os.path.join(get_dump_output_dir(), os.path.basename(META['input_file']))
    obj = torch.load(fpath, map_location="cpu")
    assert torch.allclose(META['o_extend'].to('cpu'), obj['outputs']['o_extend'], atol=1e-2, rtol=1e-2), \
        "Output mismatch between reference and replayed function"


def main():
    parser = ArgumentParser()
    parser.add_argument("-c", "--cache-dir", type=str, default='')
    parser.add_argument("-o", "--output-dir", type=str, default='./output')
    args = parser.parse_args()

    if args.cache_dir:
        os.setenv("TRITON_DUMP_DIR", args.cache_dir)

    # ############################################
    # Re-dump inputs if there are dump by the old version of tritonx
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
    # fn.benchmark(save_path=args.output_dir, print_data=True)
    fn.benchmark(save_path=args.output_dir, print_data=True,
                 flops_fn=get_flops, bytes_fn=get_bytes)


main()
