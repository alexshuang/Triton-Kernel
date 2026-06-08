import re
import sys
from pathlib import Path
from collections import Counter

import pandas as pd

COL_W = 32

INST_PATTERN = re.compile(
    r'^\s*(global_load_\w+|buffer_load_\w+|global_store_\w+|buffer_store_\w+)\b',
    re.MULTILINE
)


def collect_asm_files(path_str: str) -> list[Path]:
    path = Path(path_str)

    if not path.exists():
        raise FileNotFoundError(f'路径不存在: {path}')

    if path.is_file():
        if path.suffix != '.amdgcn':
            raise ValueError(f'输入文件不是 .amdgcn: {path}')
        return [path]

    if path.is_dir():
        files = sorted(p for p in path.rglob('*.amdgcn') if p.is_file())
        if not files:
            raise FileNotFoundError(f'目录下未找到任何 .amdgcn 文件: {path}')
        return files

    raise ValueError(f'不支持的路径类型: {path}')


def count_mem_insts(filepath: Path) -> Counter:
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()
    return Counter(INST_PATTERN.findall(content))


def counter_to_row(filepath: Path, counter: Counter) -> dict:
    row = {'asm_file': str(filepath)}
    row.update(counter)
    return row


def build_dataframe(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).fillna(0)

    inst_cols = [c for c in df.columns if c != 'asm_file']
    if inst_cols:
        df[inst_cols] = df[inst_cols].astype(int)

    load_cols = sorted(
        c for c in inst_cols
        if c.startswith('global_load_') or c.startswith('buffer_load_')
    )
    store_cols = sorted(
        c for c in inst_cols
        if c.startswith('global_store_') or c.startswith('buffer_store_')
    )

    return df[['asm_file'] + load_cols + store_cols]


def print_counter_report(filepath: Path, counter: Counter) -> None:
    groups = {
        'global_load': {},
        'buffer_load': {},
        'global_store': {},
        'buffer_store': {},
    }

    for inst, cnt in counter.items():
        for prefix in groups:
            if inst.startswith(prefix + '_'):
                groups[prefix][inst] = cnt
                break

    total_load = sum(cnt for inst, cnt in counter.items() if '_load_' in inst)
    total_store = sum(cnt for inst, cnt in counter.items() if '_store_' in inst)
    total_all = total_load + total_store

    sep = '-' * COL_W

    def print_group(prefix: str, insts: dict) -> None:
        is_load = 'load' in prefix
        ls_total = total_load if is_load else total_store
        ls_label = 'Load' if is_load else 'Store'
        group_total = sum(insts.values())
        pct_of_ls = (group_total / ls_total * 100) if ls_total else 0.0

        print(f"\n  [{prefix}_*]  共 {group_total} 条  (占所有 {ls_label}: {pct_of_ls:.2f}%)")

        if not insts:
            return

        print(f"  {'指令':<{COL_W}} {'条数':>6}  {'占所有' + ls_label:>12}")
        print(f"  {sep} {'------':>6}  {'------------':>12}")

        for inst in sorted(insts):
            cnt = insts[inst]
            pct = (cnt / ls_total * 100) if ls_total else 0.0
            print(f"  {inst:<{COL_W}} {cnt:>6}  {pct:>11.2f}%")

    print("=" * 72)
    print(f"  文件: {filepath}")
    print("=" * 72)
    print(f"\n  总 Load  指令: {total_load:>6} 条  (load 内占比分母 = 100%)")
    print(f"  总 Store 指令: {total_store:>6} 条  (store 内占比分母 = 100%)")
    print(f"  全部 L/S 指令: {total_all:>6} 条")

    for prefix in ['global_load', 'buffer_load', 'global_store', 'buffer_store']:
        print_group(prefix, groups[prefix])

    print("\n" + "=" * 72)


def make_output_csv_name(input_path: str) -> str:
    p = Path(input_path)
    if p.is_file():
        return f"{p.stem}_load_store_inst_counts.csv"
    return f"{p.name}_load_store_inst_counts.csv"


def main():
    if len(sys.argv) < 2:
        print("Usage: python count_load_store_insts.py <asm_file_or_dir>")
        sys.exit(1)

    input_path = sys.argv[1]
    asm_files = collect_asm_files(input_path)

    rows = []
    total_counter = Counter()

    for asm_file in asm_files:
        counter = count_mem_insts(asm_file)
        rows.append(counter_to_row(asm_file, counter))
        print_counter_report(asm_file, counter)
        total_counter += counter

    df = build_dataframe(rows)

    out_csv = make_output_csv_name(input_path)
    df.to_csv(out_csv, index=False, encoding='utf-8')

    print(f"\n共统计 {len(asm_files)} 个 .amdgcn 文件")
    print(f"CSV 已生成: {out_csv}")

    if len(asm_files) > 1:
        print_counter_report(Path("ALL FILES TOTAL"), total_counter)


if __name__ == '__main__':
    main()
