import torch
import sys
from pathlib import Path


def all_same_and_value(x: torch.Tensor):
    if x.numel() == 0:
        return False, None

    first = x.flatten()[0]
    if torch.all(x == first):
        return True, first.item()
    else:
        return False, None


def format_tensor(name, t, indent=2):
    pad = " " * indent
    header = f"{pad}{name}: shape={list(t.shape)}, dtype={t.dtype}"
    numel = t.numel()
    if numel == 0:
        return f"{header}\n{pad}  []"
    flat = t.flatten()
    if numel <= 256:
        values = flat.tolist()
        values_str = ", ".join(f"{v}" for v in values)
    else:
        head = flat[:8].tolist()
        tail = flat[-8:].tolist()
        head_str = ", ".join(f"{v}" for v in head)
        tail_str = ", ".join(f"{v}" for v in tail)
        values_str = f"{head_str}, ...... ({numel} elements total) ......, {tail_str}"
    is_same, _ = all_same_and_value(t)
    return f"{header}\n{pad}  [{values_str}] [all same = {is_same}]"


def print_value(key, val, indent=2):
    pad = " " * indent
    if isinstance(val, torch.Tensor):
        print(format_tensor(key, val, indent))
    elif isinstance(val, dict):
        print(f"{pad}{key}: <dict, {len(val)} keys>")
        for k, v in val.items():
            if k == 'kv_indices':
                print(v)
            print_value(f"{key}.{k}", v, indent + 2)
    elif isinstance(val, (list, tuple)):
        print(f"{pad}{key}: <{type(val).__name__}, len={len(val)}>")
        for i, v in enumerate(val):
            print_value(f"{key}[{i}]", v, indent + 2)
    else:
        print(f"{pad}{key}: {val}")


def inspect_pt(path: Path):
    print(f"\n{'='*60}")
    print(f"File: {path}")
    print(f"Size: {path.stat().st_size / 1024:.1f} KB")
    print(f"{'='*60}")

    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"  [ERROR] Failed to load: {e}")
        return

    print(f"Type: {type(data).__name__}")

    if isinstance(data, dict):
        print(f"Keys ({len(data)}): {list(data.keys())}")
        print("Contents:")
        for k, v in data.items():
            print_value(str(k), v, indent=2)
    elif isinstance(data, torch.Tensor):
        print(format_tensor("tensor", data, indent=2))
    elif isinstance(data, (list, tuple)):
        print(f"Length: {len(data)}")
        for i, v in enumerate(data):
            print_value(f"[{i}]", v, indent=2)
    else:
        print(f"  {data}")


def main():
    if len(sys.argv) < 2:
        search_dir = Path(".")
    else:
        search_target = Path(sys.argv[1])

    if not search_target.is_dir():
        return inspect_pt(search_target)

    search_dir = search_target
    pt_files = sorted(search_dir.rglob("*.pt"))

    if not pt_files:
        print(f"No *.pt files found in {search_dir}")
        return

    print(f"Found {len(pt_files)} .pt file(s) in {search_dir.resolve()}")

    for pt_file in pt_files:
        inspect_pt(pt_file)


if __name__ == "__main__":
    main()
