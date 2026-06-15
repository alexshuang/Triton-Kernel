import os
import torch
import triton
import tritonx
# import aiter.ops.triton.extend_attention as ext_mod
from aiter.ops.triton.extend_attention import (
    _fwd_kernel_v2, _fwd_kernel_v2_decode
)
import itertools
from argparse import ArgumentParser


def generate_configs(config):
    keys = list(config.keys())
    values = list(config.values())
    configs_list = []
    for combination in itertools.product(*values):
        cfg = dict(zip(keys, combination))
        configs_list.append(cfg)
    return configs_list


def get_triton_configs():
    config = {
        "BLOCK_M": [16, 32, 64, 128],
        # "BLOCK_N": [16, 32, 64, 128],
        "BLOCK_N": [32, 64, 128],
        "waves_per_eu": [1],
        # "num_warps": [2, 4, 8], # perf 1.5
        "num_warps": [2, 4], # perf 1.5
        "schedule_hint": ["none", "attention", "local-prefetch"],
        "matrix_instr_nonkdim": [16],
        "num_stages": [1, 2, 3],
        "sched_latency": ["none", "mmac5-ds10"],
        "kpack": [1, 2],
        # "USE_MLS": [True, False],
        "USE_MLS": [False],
    }

    tt_configs = []
    for c in generate_configs(config):
        if 'num_warps' in c:
            num_warps = c['num_warps']
            del c['num_warps']
        else:
            num_warps = 4

        if 'num_stages' in c:
            num_stages = c['num_stages']
            del c['num_stages']
        else:
            num_stages = 1

        tt_configs.append(triton.Config(c, num_warps=num_warps, num_stages=num_stages))

    return tt_configs


# _fwd_kernel_v2
def prune_configs(configs, nargs, **kwargs):
    def _prune(config):
        c = config.all_kwargs()
        if c['BLOCK_M'] < 128:
            return True

    res = [c for c in configs if not _prune(c)]
    return res


# _fwd_kernel_v2_decode
def decode_prune_configs(configs, nargs, **kwargs):
    def _prune(config):
        c = config.all_kwargs()
        if c['BLOCK_M'] > 16:
            return True

    res = [c for c in configs if not _prune(c)]
    return res


# hcutune key for :func:`_fwd_kernel_v2`. JSON block-size lookup uses :func:`_get_config_v2`
# ``want7`` only; these names add kernel constexprs (``SKIP_PREFIX_CUSTOM_MASK``,
# ``xai_temperature_len``) used for autotune but not in the V2 JSON key.
# Log alignment (e.g. ``fp8_dp2_tp8_415_triton_rocm_nomtp.log`` ~2291): ``kv_group_num = q.size(-2)//k.size(-2)``,
# ``Lq``/``Lv`` last dims, ``USE_CUSTOM_MASK = custom_mask is not None``, ``HAS_SINK = sinks is not None``.
HCUTUNE_KEY_V2 = [
    # grid
    "batch_size",
    "max_len_extend",
    # other
    "kv_group_num",
    "Lq",
    "Lv",
    "USE_CUSTOM_MASK",
    "IS_CAUSAL",
    "SKIP_PREFIX_CUSTOM_MASK",
    "HAS_SINK",
    "SLIDING_WINDOW_SIZE",
    "xai_temperature_len",
    "CONST_LEN_EXTEND",
]

# ext_mod._fwd_kernel_v2 = triton.autotune(
#     configs=get_triton_configs(),
#     key=HCUTUNE_KEY_V2,
# )(ext_mod._fwd_kernel_v2)

# ext_mod._fwd_kernel_v2_decode = triton.autotune(
#     configs=get_triton_configs(),
#     key=HCUTUNE_KEY_V2,
# )(ext_mod._fwd_kernel_v2_decode)

# fn = tritonx.replay_inputs(ext_mod.extend_attention_fwd)


__fwd_kernel_v2 = triton.autotune(
    configs=get_triton_configs(),
    key=HCUTUNE_KEY_V2,
    # prune_configs_by={"early_config_prune": prune_configs},
)(_fwd_kernel_v2)

__fwd_kernel_v2_decode = triton.autotune(
    configs=get_triton_configs(),
    key=HCUTUNE_KEY_V2,
    prune_configs_by={"early_config_prune": decode_prune_configs},
)(_fwd_kernel_v2_decode)


def extend_attention_fwd(
    q_extend,
    k_extend,
    v_extend,
    o_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    custom_mask,
    is_causal,
    mask_indptr,
    max_len_extend,
    sm_scale=None,
    logit_cap=0.0,
    skip_prefix_custom_mask=True,
    config=None,
    k_scale=None,
    v_scale=None,
    sliding_window_size=-1,
    sinks=None,
    window_kv_offsets=None,
    xai_temperature_len=-1,
    force_v2_prefill: bool = False,
):
    """
    q_extend, k_extend, v_extend, o_extend: contiguous tensors

    k_buffer, v_buffer: (prefix + extend) tensors in mem_manager

    Through ``config`` the signature matches the original aiter API. v2 / sglang
    extensions follow with defaults. ``k_scale`` / ``v_scale`` must both be
    ``None`` or both set (``float`` / ``int`` like sglang, or 1-element
    ``torch.Tensor`` on device); if both are set, :func:`_fwd_kernel_v2` is used.

    If ``force_v2_prefill`` is True and v2 is active, always use :func:`_fwd_kernel_v2`
    even when ``max_len_extend < 32`` (for tests / parity vs :func:`_fwd_kernel_v2_decode`).
    """
    # force_v2_prefill = True
    Lq, Lv = (
        q_extend.shape[-1],
        v_extend.shape[-1],
    )

    if Lq == 576:
        BLOCK_DMODEL = 512
        BLOCK_DPE = 64
    elif Lq == 288:
        BLOCK_DMODEL = 256
        BLOCK_DPE = 32
    elif Lq == 192:
        BLOCK_DMODEL = 128
        BLOCK_DPE = 64
    else:
        BLOCK_DMODEL = triton.next_power_of_2(Lq)
        BLOCK_DPE = 0
    BLOCK_DV = triton.next_power_of_2(Lv)

    sm_scale = sm_scale or 1.0 / (Lq**0.5)
    batch_size, head_num = qo_indptr.shape[0] - 1, q_extend.shape[1]
    kv_head_num = k_extend.shape[1]
    kv_group_num = head_num // kv_head_num

    USE_CUSTOM_MASK = custom_mask is not None
    # Skip custom mask for prefix part
    SKIP_PREFIX_CUSTOM_MASK = skip_prefix_custom_mask

    use_v2 = k_scale is not None or v_scale is not None
    use_v2_decode = (
        use_v2 and max_len_extend < 32 and not force_v2_prefill
    )
    USE_SLIDING_WINDOW = sliding_window_size > 0

    def decode_grid(META):
        q_seq = max(META["BLOCK_M"] // kv_group_num, 1)
        return (
            batch_size,
            kv_head_num,
            triton.cdiv(max_len_extend, q_seq),
        )

    if use_v2_decode:
        grid = decode_grid
    else:
        grid = lambda META: (batch_size, head_num,
                             triton.cdiv(max_len_extend, META['BLOCK_M']))

    stride_args = (
        q_extend.stride(0),
        q_extend.stride(1),
        k_extend.stride(0),
        k_extend.stride(1),
        v_extend.stride(0),
        v_extend.stride(1),
        o_extend.stride(0),
        o_extend.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        v_buffer.stride(0),
        v_buffer.stride(1),
    )

    block_const = dict(
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_DV=BLOCK_DV,
        Lq=Lq,
        Lv=Lv,
        USE_CUSTOM_MASK=USE_CUSTOM_MASK,
        IS_CAUSAL=is_causal,
        SKIP_PREFIX_CUSTOM_MASK=SKIP_PREFIX_CUSTOM_MASK,
        STORE_TRANSPOSE=True,
    )

    if use_v2:
        HAS_SINK = sinks is not None
        assert k_scale is not None and v_scale is not None, "k_scale and v_scale must both be set"
        # k_scale / v_scale kept in Python API; v2 kernel TEMP omits them for perf vs v1.
        if use_v2_decode:
            __fwd_kernel_v2_decode[grid](
                q_extend,
                k_extend,
                v_extend,
                o_extend,
                k_buffer,
                v_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                custom_mask,
                mask_indptr,
                sinks,
                window_kv_offsets,
                sm_scale,
                k_scale,
                v_scale,
                *stride_args,
                SLIDING_WINDOW_SIZE=sliding_window_size,
                logit_cap=logit_cap,
                xai_temperature_len=xai_temperature_len,
                HAS_SINK=HAS_SINK,
                kv_group_num=kv_group_num,
                num_query_heads=head_num,
                BLOCK_DMODEL=BLOCK_DMODEL,
                BLOCK_DPE=BLOCK_DPE,
                BLOCK_DV=BLOCK_DV,
                Lq=Lq,
                Lv=Lv,
                USE_CUSTOM_MASK=USE_CUSTOM_MASK,
                IS_CAUSAL=is_causal,
                SKIP_PREFIX_CUSTOM_MASK=SKIP_PREFIX_CUSTOM_MASK,
                STORE_TRANSPOSE=True,
                batch_size=batch_size,
                max_len_extend=max_len_extend,
            )
        else:
            __fwd_kernel_v2[grid](
                q_extend,
                k_extend,
                v_extend,
                o_extend,
                k_buffer,
                v_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                custom_mask,
                mask_indptr,
                sinks,
                window_kv_offsets,
                sm_scale,
                k_scale,
                v_scale,
                kv_group_num,
                *stride_args,
                SLIDING_WINDOW_SIZE=sliding_window_size,
                logit_cap=logit_cap,
                xai_temperature_len=xai_temperature_len,
                HAS_SINK=HAS_SINK,
                BLOCK_DMODEL=BLOCK_DMODEL,
                BLOCK_DPE=BLOCK_DPE,
                BLOCK_DV=BLOCK_DV,
                Lq=Lq,
                Lv=Lv,
                USE_CUSTOM_MASK=USE_CUSTOM_MASK,
                IS_CAUSAL=is_causal,
                SKIP_PREFIX_CUSTOM_MASK=SKIP_PREFIX_CUSTOM_MASK,
                STORE_TRANSPOSE=True,
                head_num=head_num,
                batch_size=batch_size,
                max_len_extend=max_len_extend,
            )


def main():
    parser = ArgumentParser()
    parser.add_argument("-d", "--dump-dir", type=str, default='')
    parser.add_argument("-o", "--output-dir", type=str, default='./output')
    parser.add_argument("-f", "--pt-manifest", type=str, default='')
    args = parser.parse_args()

    if args.dump_dir:
        os.setenv("TRITON_DUMP_DIR", args.dump_dir)

    fn = tritonx.replay_inputs(extend_attention_fwd)

    # benchmark
    fn.benchmark(save_path=args.output_dir, print_data=True, pt_manifest=args.pt_manifest)


if __name__ == '__main__':
    main()
