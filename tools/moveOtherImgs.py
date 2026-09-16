import os
import sys
import shutil
import argparse
from pathlib import Path

# 保证 Windows 控制台能正确显示中文
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# 支持的图像文件扩展名（小写）
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

# 计算项目根目录（tools 目录的上一级）
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# 默认目录路径
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "datasets" / "val" / "images"
DEFAULT_OTHER_DIR = PROJECT_ROOT / "datasets" / "val" / "otherimgs"


def resolve_path(p: str, default_path: Path) -> Path:
    """
    解析路径，智能适配：
    1. 绝对路径直接返回
    2. 当前目录存在的路径
    3. 项目根目录下的路径
    4. datasets 下的路径（如传入 'val/images' 或 'val/otherimgs' 自动解析为 datasets/val/...）
    """
    if not p:
        return default_path
    path = Path(p)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    if (PROJECT_ROOT / path).exists():
        return (PROJECT_ROOT / path).resolve()
    if (PROJECT_ROOT / "datasets" / path).exists():
        return (PROJECT_ROOT / "datasets" / path).resolve()
    # 如果目标是尚未创建的目录（例如 otherimgs 尚未创建）
    # 若以 val/ 开头，优先视为 datasets/val/
    if str(path).replace('\\', '/').startswith('val/'):
        return (PROJECT_ROOT / "datasets" / path).resolve()
    return (PROJECT_ROOT / path).resolve()


def get_json_prefixes(json_dir: Path) -> set:
    """获取指定目录下所有 JSON 文件的无后缀名称（前缀集合）"""
    if not json_dir.exists() or not json_dir.is_dir():
        return set()
    return {
        f.stem
        for f in json_dir.iterdir()
        if f.is_file() and f.suffix.lower() == '.json'
    }


def get_image_files(image_dir: Path) -> list:
    """获取指定目录下所有支持格式的图像文件列表（仅根层级文件，不包含子目录）"""
    if not image_dir.exists() or not image_dir.is_dir():
        return []
    return [
        f
        for f in image_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]


def check_status(images_dir: Path, other_dir: Path, json_dir: Path = None):
    """查看当前图像与 JSON 匹配统计信息"""
    if json_dir is None:
        json_dir = images_dir

    print("\n" + "=" * 60)
    print("【当前数据集状态统计】")
    print(f"  图像目录 (images)   : {images_dir}")
    print(f"  JSON 目录 (json)     : {json_dir}")
    print(f"  分流目录 (otherimgs): {other_dir}")
    print("-" * 60)

    images = get_image_files(images_dir)
    json_prefixes = get_json_prefixes(json_dir)
    other_images = get_image_files(other_dir)

    unmatched = [img for img in images if img.stem not in json_prefixes]
    matched = [img for img in images if img.stem in json_prefixes]

    print(f"  [images] 目录中图像总数 : {len(images)}")
    print(f"  [json]   找到 JSON 文件数: {len(json_prefixes)}")
    print(f"  [images] 有对应 JSON 图像: {len(matched)}")
    print(f"  [images] 无对应 JSON 图像: {len(unmatched)}")
    print(f"  [otherimgs] 目录中图像数 : {len(other_images)}")

    if unmatched:
        print(f"\n  待移至 otherimgs 的图像示例（前 5 个）:")
        for img in unmatched[:5]:
            print(f"    - {img.name}")
        if len(unmatched) > 5:
            print(f"    ... 共 {len(unmatched)} 个文件")
    else:
        print("  [images] 中所有图像均有对应的 JSON 文件。")
    print("=" * 60 + "\n")


def move_unmatched_to_other(images_dir: Path, other_dir: Path, json_dir: Path = None, dry_run: bool = False):
    """
    将 images_dir 中没有对应 json 文件的图像移动到 other_dir。
    如果 other_dir 不存在则自动创建。
    """
    if json_dir is None:
        json_dir = images_dir

    if not images_dir.exists():
        print(f"[错误] 图像目录不存在: {images_dir}")
        return

    json_prefixes = get_json_prefixes(json_dir)
    images = get_image_files(images_dir)

    unmatched = [img for img in images if img.stem not in json_prefixes]

    print("\n" + "=" * 60)
    print(f"{'[模拟运行] ' if dry_run else ''}开始将无对应 JSON 的图像移出到 otherimgs...")
    print(f"  源目录: {images_dir}")
    print(f"  目标:   {other_dir}")
    print(f"  扫描到图像: {len(images)} 张，JSON 文件: {len(json_prefixes)} 个")
    print(f"  待移动图像: {len(unmatched)} 张")
    print("-" * 60)

    if not unmatched:
        print("未发现无对应 JSON 的图像，无需移动。")
        print("=" * 60 + "\n")
        return

    if not dry_run:
        other_dir.mkdir(parents=True, exist_ok=True)

    moved_count = 0
    for img in unmatched:
        dest_path = other_dir / img.name
        if dry_run:
            print(f"  [待移动] {img.name} -> {dest_path}")
            moved_count += 1
        else:
            try:
                if dest_path.exists():
                    print(f"  [覆盖] 目标文件已存在，将被覆盖: {dest_path.name}")
                shutil.move(str(img), str(dest_path))
                moved_count += 1
                print(f"  [已移动] {img.name}")
            except Exception as e:
                print(f"  [失败] 移动 {img.name} 失败: {e}")

    print("-" * 60)
    print(f"{'[模拟] ' if dry_run else ''}操作完成: 共处理 {moved_count}/{len(unmatched)} 个文件。")
    print(f"当前 images 剩余图像: {len(images) - (moved_count if not dry_run else 0)} 张。")
    print("=" * 60 + "\n")


def restore_from_other(other_dir: Path, images_dir: Path, dry_run: bool = False):
    """
    将 other_dir 中的图像文件移回 images_dir。
    """
    if not other_dir.exists():
        print(f"[提示] 分流目录不存在: {other_dir}，无需还原。")
        return

    other_images = get_image_files(other_dir)

    print("\n" + "=" * 60)
    print(f"{'[模拟运行] ' if dry_run else ''}开始将 otherimgs 中的图像移回 images...")
    print(f"  源目录: {other_dir}")
    print(f"  目标:   {images_dir}")
    print(f"  发现待还原图像: {len(other_images)} 张")
    print("-" * 60)

    if not other_images:
        print("otherimgs 目录中没有图像文件，无需还原。")
        print("=" * 60 + "\n")
        return

    if not dry_run:
        images_dir.mkdir(parents=True, exist_ok=True)

    moved_count = 0
    for img in other_images:
        dest_path = images_dir / img.name
        if dry_run:
            print(f"  [待还原] {img.name} -> {dest_path}")
            moved_count += 1
        else:
            try:
                if dest_path.exists():
                    print(f"  [覆盖] 目标文件已存在，将被覆盖: {dest_path.name}")
                shutil.move(str(img), str(dest_path))
                moved_count += 1
                print(f"  [已还原] {img.name}")
            except Exception as e:
                print(f"  [失败] 移动 {img.name} 失败: {e}")

    print("-" * 60)
    print(f"{'[模拟] ' if dry_run else ''}操作完成: 共还原 {moved_count}/{len(other_images)} 个图像到 images 目录。")
    print("=" * 60 + "\n")


def interactive_menu(images_dir: Path, other_dir: Path, json_dir: Path):
    """终端交互式菜单"""
    while True:
        print("\n" + "=" * 60)
        print("         YOLO 数据集图像分离与还原管理工具")
        print("=" * 60)
        print(f"  图像目录 (images)   : {images_dir}")
        print(f"  分流目录 (otherimgs): {other_dir}")
        print("-" * 60)
        print("  [1] 移出：将 images 中无对应 JSON 的图像移动到 otherimgs")
        print("  [2] 还原：将 otherimgs 中的所有图像移回 images")
        print("  [3] 检查：查看当前两目录下的图像与 JSON 匹配状态")
        print("  [0] 退出")
        print("=" * 60)

        choice = input("请输入选项数字 [0-3] 并回车: ").strip()

        if choice == "1":
            move_unmatched_to_other(images_dir, other_dir, json_dir)
        elif choice == "2":
            restore_from_other(other_dir, images_dir)
        elif choice == "3":
            check_status(images_dir, other_dir, json_dir)
        elif choice == "0":
            print("已退出。")
            break
        else:
            print("[警告] 输入无效，请输入 0、1、2 或 3。")


def main():
    parser = argparse.ArgumentParser(
        description="YOLO 数据集图像分流与还原工具：分离/还原无对应 JSON 文件的图像"
    )
    parser.add_argument(
        "--to-other", "-to",
        action="store_true",
        help="执行移出操作：将 images 中无对应 json 的图像移动到 otherimgs"
    )
    parser.add_argument(
        "--to-images", "-ti",
        action="store_true",
        help="执行还原操作：将 otherimgs 中的所有图像文件移回 images"
    )
    parser.add_argument(
        "--check", "-c",
        action="store_true",
        help="仅检查并显示当前统计状态，不执行移动"
    )
    parser.add_argument(
        "--dry-run", "-d",
        action="store_true",
        help="模拟执行，打印操作过程但不真正移动文件"
    )
    parser.add_argument(
        "--images-dir", "-i",
        type=str,
        default=str(DEFAULT_IMAGES_DIR),
        help=f"图像目录路径 (默认: {DEFAULT_IMAGES_DIR})"
    )
    parser.add_argument(
        "--other-dir", "-o",
        type=str,
        default=str(DEFAULT_OTHER_DIR),
        help=f"分流保存目录路径 (默认: {DEFAULT_OTHER_DIR})"
    )
    parser.add_argument(
        "--json-dir", "-j",
        type=str,
        default=None,
        help="JSON 标注文件所在目录路径 (默认与 --images-dir 相同)"
    )

    args = parser.parse_args()

    images_dir = resolve_path(args.images_dir, DEFAULT_IMAGES_DIR)
    other_dir = resolve_path(args.other_dir, DEFAULT_OTHER_DIR)
    json_dir = resolve_path(args.json_dir, images_dir) if args.json_dir else images_dir

    if args.check:
        check_status(images_dir, other_dir, json_dir)
    elif args.to_other:
        move_unmatched_to_other(images_dir, other_dir, json_dir, dry_run=args.dry_run)
    elif args.to_images:
        restore_from_other(other_dir, images_dir, dry_run=args.dry_run)
    else:
        # 没有传入操作参数时，启动交互式菜单
        interactive_menu(images_dir, other_dir, json_dir)


if __name__ == "__main__":
    main()
