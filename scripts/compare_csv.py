import argparse
import pandas as pd
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "files", nargs=2,
        help="The selected compare files, e.g. 'a.csv b.csv'"
    )
    parser.add_argument("--key", default='*.pt',
                        help="key column, e.g. '*.pt'")
    parser.add_argument("--split-column", default='triton',
                        help="split point column, e.g. 'triton'")
    parser.add_argument("-o", "--output", default="output.csv", help="output csv path")
    args = parser.parse_args()

    a_path, b_path = args.files

    df_a = pd.read_csv(a_path)
    df_b = pd.read_csv(b_path)

    if list(df_a.columns) != list(df_b.columns):
        raise ValueError("a.csv 和 b.csv 的列名或列顺序不一致")

    if args.key not in df_a.columns:
        raise ValueError(f"key 列不存在: {args.key}")

    if args.split_column not in df_a.columns:
        raise ValueError(f"split-column 不存在: {args.split_column}")

    cols = list(df_a.columns)
    split_idx = cols.index(args.split_column)

    common_cols = cols[:split_idx]          # triton 之前，不含 triton
    tail_cols = cols[split_idx:]            # triton 及之后

    if args.key not in common_cols:
        raise ValueError(f"key 列 {args.key} 必须位于 split-column {args.split_column} 之前")

    df_a_renamed = df_a[[args.key] + [c for c in tail_cols if c != args.key]].copy()
    df_a_renamed = df_a_renamed.rename(
        columns={c: f"{c}_a" for c in tail_cols if c != args.key}
    )

    df_b_renamed = df_b[[args.key] + [c for c in tail_cols if c != args.key]].copy()
    df_b_renamed = df_b_renamed.rename(
        columns={c: f"{c}_b" for c in tail_cols if c != args.key}
    )

    common_part = df_a[common_cols].copy()

    merged_tail = df_a_renamed.merge(df_b_renamed, on=args.key, how="inner")
    result = common_part.merge(merged_tail, on=args.key, how="inner")

    a_col = f"{args.split_column}_a"
    b_col = f"{args.split_column}_b"

    a_vals = pd.to_numeric(result[a_col], errors="coerce")
    b_vals = pd.to_numeric(result[b_col], errors="coerce")

    result[f"{args.split_column}_diff"] = a_vals - b_vals
    result[f"{args.split_column}_ratio"] = np.where(b_vals != 0, a_vals / b_vals, np.nan)

    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
