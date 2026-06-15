import torch
import os
import tritonx
from tritonx import get_dump_output_dir, get_peak_performance
from aiter.ops.triton.extend_attention import extend_attention_fwd
from argparse import ArgumentParser


def get_flops(META):
    qo_indptr, q_extend = META['qo_indptr'], META['q_extend']
    Lq, Lv = q_extend.shape[-1], META['v_extend'].shape[-1]
    kv_indptr, IS_CAUSAL = META['kv_indptr'], META['is_causal']

    head_num = q_extend.shape[1]
    Se = torch.diff(qo_indptr).to(torch.int64)
    Sp = torch.diff(kv_indptr).to(torch.int64)

    flops_prefix = 0
    for m, n in zip(Se, Sp):
        flops_prefix += 2 * m * head_num * n * (Lq + Lv)

    flops_extend = 0
    for m in Se:
        flops_extend += 2 * m * head_num * m * (Lq + Lv)

    flops_prefix, flops_extend = flops_prefix.item(), flops_extend.item()

    if IS_CAUSAL:
        flops_extend /= 2

    flops = flops_prefix + flops_extend
    return flops, get_peak_performance(q_extend.dtype)['flops']


def get_bytes(META):
    q_extend, k_extend, v_extend = META['q_extend'], META['k_extend'], META['v_extend']
    o_extend, kv_indptr, custom_mask = META['o_extend'], META['kv_indptr'], META['custom_mask']
    k_buffer, v_buffer = META['k_buffer'], META['v_buffer']

    Sp = torch.diff(kv_indptr).sum().item()

    total_bytes = 0
    total_bytes += q_extend.numel() * q_extend.element_size()
    total_bytes += k_extend.numel() * k_extend.element_size()
    total_bytes += v_extend.numel() * v_extend.element_size()
    total_bytes += o_extend.numel() * o_extend.element_size()
    total_bytes += (Sp * torch.tensor(k_buffer.shape[1:]).prod().item()) * k_buffer.element_size()
    total_bytes += (Sp * torch.tensor(v_buffer.shape[1:]).prod().item()) * v_buffer.element_size()
    if custom_mask is not None:
        total_bytes += custom_mask.numel() * custom_mask.element_size()
    return total_bytes, get_peak_performance(q_extend.dtype)['bw']


def main():
    parser = ArgumentParser()
    parser.add_argument("-c", "--cache-dir", type=str, default='')
    parser.add_argument("-o", "--output-dir", type=str, default='./output')
    args = parser.parse_args()

    if args.cache_dir:
        os.setenv("TRITON_DUMP_DIR", args.cache_dir)

    fn = tritonx.replay_inputs(extend_attention_fwd)

    # benchmark
    print("benchmark ...")
    fn.benchmark(save_path=args.output_dir, print_data=True,
                 flops_fn=get_flops, bytes_fn=get_bytes)


if __name__ == '__main__':
    main()
