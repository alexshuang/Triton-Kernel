import tritonx
from aiter.ops.triton.extend_attention import extend_attention_fwd


# Group grids by keys
# autotune keys without grid keys
keys = [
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
fn = tritonx.replay_inputs(extend_attention_fwd)
# Prune files by grid, keep the checkpoint grid
# checkpoint grid includes:
# 1. min and max grids
# 2. next-power-of-2 or closest to next-power-of-2
pruned = fn.prune_files_by_grids(keys)

# show info
grids = fn.get_grids_by_key(keys)
for k, v in pruned.items():
    print(f"Origin key {k}: {len(grids[k])} files")
    print(f"  Grids: {[g for _, g in grids[k]]}")
    print(f"  Files: {[f.name for f, _ in grids[k]]}")
    print(f"After pruning: {len(v)} files")
    print(f"  Grids: {[g for _, g in v]}")
    print(f"  Files: {[f.name for f, _ in v]}")

pruned_files = [f for lst in pruned.values() for f, _ in lst]
print(f"Final: {len(pruned_files)} files")
for p in pruned_files:
    print(f"  {p}")

with open("pt_manifest.txt", "w") as fp:
    for f in pruned_files:
        fp.write(f"{f}\n")
print(f"\nCreated pt_manifest.txt")
