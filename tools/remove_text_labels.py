#!/usr/bin/env python3
"""
遍历指定文件夹下的 JSON 文件，去除 `shapes` 中 label 包含 "text" 的元素并写回文件。
用法示例：
  python tools/remove_text_labels.py path/to/folder --recursive --backup
"""
from pathlib import Path
import argparse
import json
import sys


def process_file(path: Path, backup: bool = False):
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
    except Exception as e:
        print(f"[ERROR] 读取或解析 JSON 失败: {path} -> {e}")
        return False, 0

    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        return False, 0

    new_shapes = []
    removed = 0
    for s in shapes:
        label = s.get("label") if isinstance(s, dict) else None
        if isinstance(label, str) and "text" in label:
            removed += 1
        else:
            new_shapes.append(s)

    if removed == 0:
        return False, 0

    data["shapes"] = new_shapes

    if backup:
        bak = path.with_suffix(path.suffix + ".bak")
        bak.write_bytes(text.encode("utf-8"))

    try:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"[ERROR] 写入文件失败: {path} -> {e}")
        return False, 0

    return True, removed


def main():
    parser = argparse.ArgumentParser(description="从 JSON 的 shapes 中移除 label 包含 'text' 的项")
    parser.add_argument("folder", nargs="?", default=".", help="目标文件夹（默认当前目录）")
    parser.add_argument("-r", "--recursive", action="store_true", help="递归查找子目录中的 JSON 文件")
    parser.add_argument("-b", "--backup", action="store_true", help="对修改的文件生成 .bak 备份")
    args = parser.parse_args()

    args.folder = "D:\\Database\\Project\\YOLO\\YoloCommon\\datasets\\val\\images" # 去除可能的引号

    p = Path(args.folder)
    if not p.exists() or not p.is_dir():
        print(f"目标不是文件夹: {p}")
        sys.exit(2)

    files = p.rglob("*.json") if args.recursive else p.glob("*.json")

    total = 0
    changed = 0
    removed_total = 0
    for f in files:
        total += 1
        ok, removed = process_file(f, backup=args.backup)
        if ok:
            changed += 1
            removed_total += removed
            print(f"[UPDATED] {f}  移除 {removed} 个元素")
        else:
            print(f"[SKIP]    {f}")

    print("\n处理完成:")
    print(f"  搜索 JSON 文件: {total}")
    print(f"  修改文件: {changed}")
    print(f"  共移除元素: {removed_total}")


if __name__ == '__main__':
    main()
