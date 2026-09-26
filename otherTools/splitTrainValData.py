import os
import sys
import glob
import json
import random
import argparse
from collections import defaultdict
import xml.etree.ElementTree as ET

# 适配 Windows 控制台编码
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def normalize_rel_path(path_str):
    """
    统一将图片路径规范化为: ./images/xxx.ext (确保不包含 datasets 目录)
    """
    p = path_str.replace("\\", "/").strip()
    if p.startswith("./datasets/"):
        p = "./" + p[len("./datasets/"):]
    elif p.startswith("datasets/"):
        p = "./" + p[len("datasets/"):]
    
    if p.startswith("images/"):
        p = "./" + p
    return p

def load_class_names(data_dir):
    """
    自动查找并读取 yaml 中的类别映射字典 {0: 'X', 1: '返回', ...}
    当读取 txt 标注时，将数字 ID 自动翻译为统一的中文类别名称
    """
    candidates = [
        os.path.join(data_dir, "conf", "img.yaml"),
        os.path.join(data_dir, "conf", "coco8_img.yaml"),
        os.path.join(data_dir, "conf", "txt.yaml"),
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                import yaml
                with open(c, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                    if isinstance(cfg, dict) and "names" in cfg:
                        names = cfg["names"]
                        if isinstance(names, dict):
                            return {str(k): str(v) for k, v in names.items()}
                        elif isinstance(names, list):
                            return {str(i): str(v) for i, v in enumerate(names)}
            except Exception:
                pass
    return {}

def get_image_labels(data_dir, img_rel_path, id_to_name=None):
    """
    根据图片相对路径 (如 ./images/0045.jpg)，自动查找并解析标签：
    1. 优先读取 JSON 标注 (X-AnyLabeling / LabelMe):
       - 严格仅在 images 根目录下读取: datasets/images/0045.json (绝不扫描子文件夹)
    2. 兼容读取 YOLO 格式 txt 标注: datasets/labels/0045.txt
       - 若存在，自动通过 id_to_name 字典将数字 ID 翻译为统一中文名称
    """
    base_name = os.path.splitext(os.path.basename(img_rel_path))[0]
    labels = []

    # 1. 严格仅在 images 根目录下读取对应的 .json 文件，忽略所有子文件夹
    json_path = os.path.join(data_dir, "images", f"{base_name}.json")
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for shape in data.get("shapes", []):
                    lbl = shape.get("label")
                    if lbl:
                        labels.append(str(lbl).strip())
            if labels:
                return labels
        except Exception:
            pass

    # 2. 兼容读取 YOLO 格式 txt 标注
    txt_path = os.path.join(data_dir, "labels", f"{base_name}.txt")
    if os.path.isfile(txt_path):
        try:
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        cid = parts[0]
                        # 若有名称映射字典，自动将数字 ID 转换为中文名称，避免命名空间分裂
                        name = id_to_name.get(cid, cid) if id_to_name else cid
                        labels.append(str(name).strip())
            if labels:
                return labels
        except Exception:
            pass

    return labels

def stratified_split(img_list, img_to_labels, val_ratio=0.2, random_seed=42, allow_share_singletons=True):
    """
    多标签分层贪心覆盖划分算法：
    - 对样本量 >= 2 的类别，强制保证训练集与验证集各至少分配 1 张不同的图；
    - 对样本量 == 1 的超稀有类别：
      如果 allow_share_singletons=True（默认启用），将该图片同时加入训练集与验证集。
      让模型既能在训练集中学到该目标，又能在验证阶段打分出指标，避免在终端评估表格中“隐形/失踪”。
    - 在保证类别最大覆盖的前提下，尽量满足目标 val_ratio 比例。
    """
    random.seed(random_seed)

    label_to_imgs = defaultdict(list)
    for img_p in img_list:
        for lbl in set(img_to_labels.get(img_p, [])):
            label_to_imgs[lbl].append(img_p)

    val_target = max(1, int(round(len(img_list) * val_ratio)))
    val_set = set()
    train_set = set()

    # 1. 只有 1 张图的单样本类别：
    # 放入 train 确保学习；若开启共享验证，同时放入 val 确保评估表格可输出该类指标
    singletons = [lbl for lbl, imgs in label_to_imgs.items() if len(imgs) == 1]
    for lbl in singletons:
        img_p = label_to_imgs[lbl][0]
        train_set.add(img_p)
        if allow_share_singletons:
            val_set.add(img_p)

    # 2. 拥有 >= 2 张图的类别：按稀缺度升序处理（稀有类别优先锁定名额）
    multi_classes = sorted(
        [lbl for lbl, imgs in label_to_imgs.items() if len(imgs) >= 2],
        key=lambda l: len(label_to_imgs[l])
    )

    for lbl in multi_classes:
        imgs = label_to_imgs[lbl]

        # 保证验证集覆盖
        if not any(img in val_set for img in imgs):
            candidates = [img for img in imgs if img not in train_set]
            if candidates:
                val_set.add(candidates[0])
            else:
                # 若全部都被前置规则分到了 train_set，从 train 调 1 张到 val
                if len(imgs) >= 2:
                    val_set.add(imgs[0])
                    train_set.discard(imgs[0])

        # 保证训练集覆盖
        if not any(img in train_set for img in imgs):
            candidates = [img for img in imgs if img not in val_set]
            if candidates:
                train_set.add(candidates[0])

    # 3. 剩余未分配的图片，按目标 val_ratio 补齐
    remaining = [p for p in img_list if p not in val_set and p not in train_set]
    random.shuffle(remaining)

    needed_val = max(0, val_target - len(val_set))
    for p in remaining[:needed_val]:
        val_set.add(p)
    for p in remaining[needed_val:]:
        train_set.add(p)

    return sorted(list(train_set)), sorted(list(val_set)), singletons

def print_coverage_report(all_imgs, train_imgs, val_imgs, img_to_labels, singletons):
    """
    打印详细的类别覆盖率报告
    """
    all_classes = set()
    train_classes = set()
    val_classes = set()

    for p in all_imgs:
        all_classes.update(img_to_labels.get(p, []))
    for p in train_imgs:
        train_classes.update(img_to_labels.get(p, []))
    for p in val_imgs:
        val_classes.update(img_to_labels.get(p, []))

    print("\n" + "=" * 55)
    print("           [REPORT] 数据集类别覆盖与划分报告")
    print("=" * 55)
    print(f"  图片总数: {len(all_imgs)} 张 (训练集: {len(train_imgs)} 张, 验证集: {len(val_imgs)} 张)")
    print(f"  类别总数: {len(all_classes)} 种")
    print(f"  训练集类别覆盖: {len(train_classes)} / {len(all_classes)} ({(len(train_classes)/max(1, len(all_classes)))*100:.1f}%)")
    print(f"  验证集类别覆盖: {len(val_classes)} / {len(all_classes)} ({(len(val_classes)/max(1, len(all_classes)))*100:.1f}%)")

    missing_in_val = all_classes - val_classes
    if missing_in_val:
        print("\n  [提示] 验证集中未包含的类别:")
        for c in missing_in_val:
            print(f"    - 【{c}】 (建议: 至少再截取 1 张带有该目标的图片，重新分配后即可进入验证集！)")
    else:
        print("\n  [OK] 所有已知类别均已完美覆盖到验证集中（100% 覆盖）！")

    shared_imgs = set(train_imgs) & set(val_imgs)
    if shared_imgs:
        print("\n  [单样本共享验证提示]")
        print("  为确保验证评估表格能够打出所有类别的指标，以下单样本图片同时加入了训练与验证：")
        for img_p in sorted(shared_imgs):
            s_lbls = [l for l in img_to_labels.get(img_p, []) if l in singletons]
            print(f"    - {img_p} -> 类别: {s_lbls}")
        print("  (提示: 该类在验证时的指标为拟合指标，后续若有新截图建议补充，以获得更客观的泛化评估)")
    print("=" * 55 + "\n")

def update_dataset_lists(data_dir="./datasets", val_ratio=0.2, force_resplit=False, random_seed=42, allow_share_singletons=True):
    img_dir = os.path.join(data_dir, "images")
    train_txt = os.path.join(data_dir, "train.txt")
    val_txt = os.path.join(data_dir, "val.txt")

    if not os.path.exists(img_dir):
        print(f"[ERROR] 未找到图片目录: {img_dir}")
        return

    # 1. 扫描所有真实存在的图片（严格仅扫描 images 根目录，不扫描任何子文件夹）
    valid_exts = ('.jpg', '.png', '.jpeg', '.bmp', '.webp')
    all_imgs = []
    for f in sorted(os.listdir(img_dir)):
        p = os.path.join(img_dir, f)
        if os.path.isfile(p) and f.lower().endswith(valid_exts):
            all_imgs.append(f"./images/{f}")

    if not all_imgs:
        print(f"[ERROR] 在 {img_dir} 中未找到任何有效图片！")
        return

    # 预加载类别字典与标注
    id_to_name = load_class_names(data_dir)
    print(f"[INFO] 正在解析 images 根目录下 {len(all_imgs)} 张图片的标注信息 (子文件夹已忽略)...")
    img_to_labels = {}
    for p in all_imgs:
        img_to_labels[p] = get_image_labels(data_dir, p, id_to_name=id_to_name)

    # 2. 读取现有的 train.txt 和 val.txt
    existing_train = []
    if os.path.exists(train_txt) and not force_resplit:
        with open(train_txt, 'r', encoding='utf-8') as f:
            existing_train = [normalize_rel_path(l) for l in f if l.strip() and normalize_rel_path(l) in all_imgs]

    existing_val = []
    if os.path.exists(val_txt) and not force_resplit:
        with open(val_txt, 'r', encoding='utf-8') as f:
            existing_val = [normalize_rel_path(l) for l in f if l.strip() and normalize_rel_path(l) in all_imgs]

    known_assigned = set(existing_train) | set(existing_val)

    # 3. 首次全量 或 强制重新划分
    if not known_assigned or force_resplit:
        print(f"[INFO] 触发全量多标签分层划分 (共 {len(all_imgs)} 张图片)...")
        train_imgs, val_imgs, singletons = stratified_split(
            all_imgs, img_to_labels, val_ratio=val_ratio, random_seed=random_seed, allow_share_singletons=allow_share_singletons
        )
    else:
        # 4. 增量更新逻辑
        new_imgs = [p for p in all_imgs if p not in known_assigned]
        if not new_imgs:
            print("[INFO] 没有检测到新增图片，当前训练集与验证集已是最新！")
            val_classes = set(c for p in existing_val for c in img_to_labels.get(p, []))
            all_classes = set(c for p in all_imgs for c in img_to_labels.get(p, []))
            missing = all_classes - val_classes
            if missing:
                print(f"[WARN] 当前验证集缺失 {len(missing)} 个类别的验证样本: {missing}")
                print("[TIP] 如需彻底重新均衡并全覆盖所有类别，请使用参数: --re-split")
            return

        print(f"[INFO] 发现 {len(new_imgs)} 张新增图片，进行增量分层分配...")
        # 统计当前验证集已覆盖类别
        val_covered = set(c for p in existing_val for c in img_to_labels.get(p, []))
        train_covered = set(c for p in existing_train for c in img_to_labels.get(p, []))

        train_imgs = list(existing_train)
        val_imgs = list(existing_val)

        for p in new_imgs:
            labels = img_to_labels.get(p, [])
            # 优先补齐验证集中未覆盖的类别 (前提是训练集已有或者该图有多份)
            has_val_missing = any(l not in val_covered for l in labels)
            if has_val_missing:
                val_imgs.append(p)
                val_covered.update(labels)
                print(f"  -> 新增图片 {p} 包含验证集未覆盖类别，自动划入验证集！")
            else:
                # 根据整体比例维持平衡
                target_val_total = int(len(all_imgs) * val_ratio)
                if len(val_imgs) < target_val_total:
                    val_imgs.append(p)
                else:
                    train_imgs.append(p)

        singletons = []

    # 5. 写入清单文件
    with open(train_txt, "w", encoding="utf-8") as f:
        for p in train_imgs:
            f.write(p + "\n")

    with open(val_txt, "w", encoding="utf-8") as f:
        for p in val_imgs:
            f.write(p + "\n")

    print_coverage_report(all_imgs, train_imgs, val_imgs, img_to_labels, singletons)
    print(f"[SUCCESS] 清单写入完成 -> {train_txt} ({len(train_imgs)} 张), {val_txt} ({len(val_imgs)} 张)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="YOLO 数据集划分与类别全覆盖工具")
    parser.add_argument("--data-dir", default="./datasets", help="数据集根目录 (默认 ./datasets)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例 (默认 0.2)")
    parser.add_argument("--re-split", action="store_true", help="强制重新全量划分，确保每个类别最大化覆盖")
    parser.add_argument("--no-share-singletons", action="store_true", help="禁止单样本图片同时用于训练与验证")
    args = parser.parse_args()

    update_dataset_lists(
        data_dir=args.data_dir,
        val_ratio=args.val_ratio,
        force_resplit=args.re_split,
        allow_share_singletons=not args.no_share_singletons
    )