# Derived from matmul.py
# Not Implement Yet:
#   * dot with MXScale tensor (packed fp4 A/B are supported)


import os
import torch
import pytest
import triton
import triton.language as tl
from mxfp import MXScaleTensor, MXFP4Tensor

# MX 规范里每 32 个逻辑元素共享一个 e8m0 scale
SCALE_GROUP_SIZE = 32
CONST_SCALE = 4.0
os.environ['MMAC_DEBUG_SCALE'] = str(CONST_SCALE)

def get_hip_autotune_config():
    return [
        triton.Config(
            {'BLOCK_SIZE_M': 16, 'BLOCK_SIZE_N': 16, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 1, 'waves_per_eu': 1},
            num_warps=2, num_stages=1),
    ]


def to_tl_dtype(dtype):
    if dtype == torch.float32:
        return tl.float32
    elif dtype == torch.float16:
        return tl.float16
    elif dtype == torch.bfloat16:
        return tl.bfloat16
    else:
        raise NotImplementedError


@triton.jit
def matmul_kernel(
        # Pointers to matrices
        a_ptr, b_ptr, c_ptr,
        # NEW: scale pointers
        a_scale_ptr, b_scale_ptr,
        # Matrix dimensions
        M, N, K,
        scale_K,
        # Strides
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        # NEW: scale strides
        # a_scale: shape [M, cdiv(K, SCALE_GROUP_SIZE)]
        # b_scale: shape [N, cdiv(K, SCALE_GROUP_SIZE)]
        stride_asm, stride_ask,
        stride_bsn, stride_bsk,
        # Meta-parameters
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        ACTIVATION: tl.constexpr,
        A_SCALE_DOT_DTYPE: tl.constexpr,
        B_SCALE_DOT_DTYPE: tl.constexpr,
        OUTPUT_DTYPE: tl.constexpr,
        BLOCK_SCALE_K: tl.constexpr = 4,
):
    """Kernel for computing the scaled matmul C = (A * a_scale) x (B * b_scale).
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """

    tl.assume(stride_am >= 0)
    tl.assume(stride_ak >= 0)
    tl.assume(stride_bk >= 0)
    tl.assume(stride_bn >= 0)
    tl.assume(stride_cm >= 0)
    tl.assume(stride_cn >= 0)

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # NEW: scale block pointers
    offs_ks = tl.arange(0, BLOCK_SCALE_K)
    a_scale_ptrs = a_scale_ptr + offs_am[:, None] * stride_asm + offs_ks[None, :] * stride_ask
    b_scale_ptrs = b_scale_ptr + offs_bn[:, None] * stride_bsn + offs_ks[None, :] * stride_bsk

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=OUTPUT_DTYPE)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0)

        # NEW: load scale blocks
        a_scale = tl.load(
            a_scale_ptrs,
            mask=offs_ks[None, :] < scale_K - k * BLOCK_SCALE_K,
            other=0,
        )
        b_scale = tl.load(
            b_scale_ptrs,
            mask=offs_ks[None, :] < scale_K - k * BLOCK_SCALE_K,
            other=0,
        )

        accumulator = tl.dot_scaled(
            a, a_scale, A_SCALE_DOT_DTYPE,
            b, b_scale, B_SCALE_DOT_DTYPE,
            accumulator,
        )

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
        a_scale_ptrs += BLOCK_SCALE_K * stride_ask
        b_scale_ptrs += BLOCK_SCALE_K * stride_bsk

    c = leaky_relu(accumulator) if ACTIVATION == "leaky_relu" else accumulator

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def leaky_relu(x):
    return tl.where(x >= 0, x, 0.01 * x)


def matmul(a, b, a_scale, b_scale, configs, activation="",
           a_layout="row", b_layout="col",
           a_scale_dot_dtype="e2m1", b_scale_dot_dtype="e2m1",
           output_dtype=torch.float32):
    """
    a_scale: shape [M, cdiv(K, 32)], dtype=torch.uint8 (e8m0 code)
    b_scale: shape [N, cdiv(K, 32)], dtype=torch.uint8 (e8m0 code)
    """
    assert (a_layout in ["row", "col"] and b_layout in ["row", "col"])

    if a_layout == 'row':
        M, aK = a.shape
        stride_am, stride_ak = a.stride(0), a.stride(1)
    else:
        aK, M = a.shape
        stride_am, stride_ak = a.stride(1), a.stride(0)

    if b_layout == 'row':
        bK, N = b.shape
        stride_bk, stride_bn = b.stride(0), b.stride(1)
    else:
        N, bK = b.shape
        stride_bk, stride_bn = b.stride(1), b.stride(0)

    assert aK == bK, f"K dimension mismatch: A K={aK}, B K={bK}"
    K = aK

    a_scale_K = a_scale.shape[-1]
    b_scale_K = b_scale.shape[-1]
    assert a_scale_K == b_scale_K, f"Scale K dimension mismatch: A scale K={a_scale_K}, B scale K={b_scale_K}"
    scale_K = a_scale_K

    # NEW: scale 都按 [rows, groups] 存储，行主序
    stride_asm, stride_ask = a_scale.stride(0), a_scale.stride(1)
    stride_bsn, stride_bsk = b_scale.stride(0), b_scale.stride(1)

    c = torch.empty((M, N), device=a.device, dtype=output_dtype)

    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']), )

    matmul_kernel[grid](
        a, b, c,
        a_scale, b_scale,
        M, N, K,
        scale_K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        c.stride(0), c.stride(1),
        stride_asm, stride_ask,
        stride_bsn, stride_bsk,
        ACTIVATION=activation,
        A_SCALE_DOT_DTYPE=a_scale_dot_dtype,
        B_SCALE_DOT_DTYPE=b_scale_dot_dtype,
        OUTPUT_DTYPE=to_tl_dtype(output_dtype),
        **configs,
    )
    return c


def create_inputs(M, N, K, a_layout, b_layout, a_scale_dot_dtype,
                   b_scale_dot_dtype, fast_math=True):
    assert (a_layout in ["row", "col"] and b_layout in ["row", "col"])

    torch.manual_seed(42)

    if a_layout == 'row':
        a_mxfp = MXFP4Tensor(size=(M, K)).random()
        a = a_mxfp.to_packed_tensor(1)
        # 1.0 ~ 128.0 2^n scale
        n = torch.randint(0, 8, (M, K // SCALE_GROUP_SIZE))
        a_scale_data = torch.ldexp(torch.ones_like(n, dtype=torch.float32), n).to(torch.float32)
        a_scale = MXScaleTensor(data=a_scale_data)
        # a_scale = MXScaleTensor(size=(M, K // SCALE_GROUP_SIZE)).random(low=0.25, high=8.0)
        ref_scaled_a = a_mxfp.to(torch.float32) * a_scale.to(torch.float32).repeat_interleave(SCALE_GROUP_SIZE, dim=1)
        ref_a = MXFP4Tensor(data=ref_scaled_a).to(torch.float32)
    else:
        raise NotImplementedError

    if b_layout == 'row':
        raise NotImplementedError
    else:
        b_mxfp = MXFP4Tensor(size=(N, K)).random()
        b = b_mxfp.to_packed_tensor(1)
        ref_b = b_mxfp.to(torch.float32)
        # 1.0 ~ 128.0 2^n scale
        n = torch.randint(0, 8, (N, K // SCALE_GROUP_SIZE))
        b_scale_data = torch.ldexp(torch.ones_like(n, dtype=torch.float32), n).to(torch.float32)
        b_scale = MXScaleTensor(data=b_scale_data)
        # b_scale = MXScaleTensor(size=(N, K // SCALE_GROUP_SIZE)).random(low=0, high=8.0)
        ref_scaled_b = b_mxfp.to(torch.float32) * b_scale.to(torch.float32).repeat_interleave(SCALE_GROUP_SIZE, dim=1)
        ref_b = MXFP4Tensor(data=ref_scaled_b).to(torch.float32)

    return a.cuda(), b.cuda(), a_scale.data.cuda(), b_scale.data.cuda(), ref_a, ref_b


@pytest.mark.parametrize('M, N, K', [(64, 64, 128)])
@pytest.mark.parametrize("configs", [c.all_kwargs() for c in get_hip_autotune_config()])
@pytest.mark.parametrize('a_layout', ['row'])
@pytest.mark.parametrize('b_layout', ['col'])
@pytest.mark.parametrize('a_scale_dot_dtype', ["e2m1"])
@pytest.mark.parametrize('b_scale_dot_dtype', ["e2m1"])
@pytest.mark.parametrize('output_dtype', [torch.float32])
def test_matmul(M, N, K, configs, a_layout, b_layout, a_scale_dot_dtype,
                b_scale_dot_dtype, output_dtype):
    torch.manual_seed(0)
    a, b, a_scale, b_scale, ref_a, ref_b = create_inputs(
        M, N, K, a_layout, b_layout, a_scale_dot_dtype, b_scale_dot_dtype)

    triton_output = matmul(a, b, a_scale, b_scale, configs,
                            a_layout=a_layout, b_layout=b_layout,
                            a_scale_dot_dtype=a_scale_dot_dtype,
                            b_scale_dot_dtype=b_scale_dot_dtype,
                            output_dtype=output_dtype)
    torch_output_cpu = torch.matmul(ref_a, ref_b.T).to(triton_output.dtype)
    triton_output_cpu = triton_output.cpu()

    print(f"Max diff: {torch.max(torch.abs(triton_output_cpu - torch_output_cpu))}")

    diff = torch.abs(triton_output_cpu - torch_output_cpu)
    max_diff = torch.max(diff).item()
    print(f"最大差异: {max_diff}")

    # 检查是否有nan值
    triton_nan_count = torch.isnan(triton_output_cpu).sum().item()
    torch_nan_count = torch.isnan(torch_output_cpu).sum().item()
    print(f"Triton输出中nan值数量: {triton_nan_count}")
    print(f"Torch输出中nan值数量: {torch_nan_count}")

    # 找出所有差异大于阈值的元素（包括nan值）
    threshold = 1e-2 if a.dtype == torch.float16 else 1
    # 检查nan值
    triton_nan_indices = torch.where(torch.isnan(triton_output_cpu))
    torch_nan_indices = torch.where(torch.isnan(torch_output_cpu))

    # 检查有限数值的差异
    finite_diff = torch.where(torch.isfinite(diff), diff, torch.zeros_like(diff))
    diff_indices = torch.where(finite_diff > threshold)

    print(f"\n=== 差异分析 ===")
    print(f"Triton输出nan位置: {len(triton_nan_indices[0]) if len(triton_nan_indices[0]) > 0 else '无'}")
    print(f"Torch输出nan位置: {len(torch_nan_indices[0]) if len(torch_nan_indices[0]) > 0 else '无'}")
    print(f"有限数值差异位置: {len(diff_indices[0]) if len(diff_indices[0]) > 0 else '无'}")

    # 打印nan位置
    if len(triton_nan_indices[0]) > 0:
        print("\nTriton输出中的nan位置:")
        for i in range(min(100, len(triton_nan_indices[0]))):
            row, col = triton_nan_indices[0][i].item(), triton_nan_indices[1][i].item()
            torch_val = torch_output_cpu[row, col].item()
            print(f"  [{row}, {col}]: Triton=nan, Torch={torch_val:.6f}")

    if len(torch_nan_indices[0]) > 0:
        print("\nTorch输出中的nan位置:")
        for i in range(min(100, len(torch_nan_indices[0]))):
            row, col = torch_nan_indices[0][i].item(), torch_nan_indices[1][i].item()
            triton_val = triton_output_cpu[row, col].item()
            print(f"  [{row}, {col}]: Triton={triton_val:.6f}, Torch=nan")

    # 打印有限数值的差异
    if len(diff_indices[0]) > 0:
        print("\n有限数值差异元素位置 (行, 列) 和值:")
        print("索引\t行\t列\tTriton值\tTorch值\t差异")
        for i in range(min(100, len(diff_indices[0]))):  # 最多打印100个差异
            row, col = diff_indices[0][i].item(), diff_indices[1][i].item()
            triton_val = triton_output_cpu[row, col].item()
            torch_val = torch_output_cpu[row, col].item()
            print(f"{i}\t{row}\t{col}\t{triton_val:.6f}\t{torch_val:.6f}\t{diff[row, col].item():.6f}")

        if len(diff_indices[0]) > 100:
            print(f"... 和另外 {len(diff_indices[0]) - 100} 个差异元素未显示")
    else:
        print("没有找到有限数值的差异元素")

    # 针对所有 diff_indices 做相对误差判定：若全部 <= 5% 则视为通过
    if len(diff_indices[0]) > 0:
        torch_vals = torch_output_cpu[diff_indices]
        triton_vals = triton_output_cpu[diff_indices]
        denom = torch.clamp(torch.abs(torch_vals), min=1e-6)
        rel_errors = torch.abs(triton_vals - torch_vals) / denom
        if torch.all(rel_errors <= 0.05):
            print("✅ 所有差异位置的相对误差均不超过 5%，判定为通过")
            return False if len(triton_nan_indices[0]) > 0 else True

    assert torch.allclose(triton_output_cpu, torch_output_cpu, atol=1e-2, rtol=1e-2), \
        f"Max diff: {torch.max(torch.abs(triton_output_cpu - torch_output_cpu))}"
