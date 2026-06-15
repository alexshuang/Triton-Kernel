import re
import os
from argparse import ArgumentParser


def extract_ir_blocks(text):
    blocks = {}
    # 正则匹配 "IR Dump Before <pass_name> ..." 开头的行
    pattern = re.compile(r'// -----// IR Dump Before ([^ ]+) .*?//----- //', re.MULTILINE)
    matches = list(pattern.finditer(text))

    for i, match in enumerate(matches, start=1):
        pass_name = match.group(1)
        start = match.end()
        # 下一个匹配起点或文本结尾作为结束
        end = matches[i].start() if i < len(matches) else len(text)
        # 截取IR块内容
        ir_block = text[start:end].strip()
        blocks[i] = (pass_name, ir_block)
    return blocks


def save_ir_blocks_to_files(blocks, save_path="."):
    for i, (pass_name, ir_block) in blocks.items():
        filename = f"{save_path}/{i}-before-{pass_name}.mlir"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(ir_block)
        print(f"Saved IR to {filename}")


def parse_args():
    parser = ArgumentParser(description="JSON dumper")

    # optional
    parser.add_argument("-o", "--output_dir", type=str, help="output dir")

    # positional
    parser.add_argument("input", type=str, help="input raw mlir file")

    return parser.parse_args()


args = parse_args()
text = open(args.input, "r").read()
blocks = extract_ir_blocks(text)

output_dir = "."
if args.output_dir:
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

save_ir_blocks_to_files(blocks, output_dir)
