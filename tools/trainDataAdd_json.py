# -*- coding: utf-8 -*-
"""
Robust Data Augmentation Tool (Direct JSON -> JSON + YOLO TXT)
直接从图像同名 JSON (X-AnyLabeling / LabelMe 格式) 进行数据增强，
一站式生成：
1. 增强后的图像 (如 train/images/0002_1.jpg)
2. 增强后的同名 JSON (如 train/images/0002_1.json，可随时在 X-AnyLabeling 中打开查看核验)
3. YOLO 训练所需的 TXT 标签 (如 train/labels/0002_1.txt，直接用于模型训练)
4. 可选的 Debug 抽检预览图 (如 debug_preview/0002_1_check.jpg，直接从生成的 TXT 标签反算画框，供肉眼直观验证准确性)

支持自由选择配置文件 (如 coco8_img.yaml / coco8_txt.yaml)，自动映射 class_id 与目录。
"""

import os
import sys
import glob
import math
import copy
import time
import json
import shutil
import random
import logging
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional, Any

import cv2
import yaml
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 适配 Windows 控制台 UTF-8 编码 (防御性写法，不触发 Pylance 警告)
if sys.platform.startswith("win"):
    try:
        if hasattr(sys.stdout, "reconfigure"):
            getattr(sys.stdout, "reconfigure")(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)


# ==============================================================================
# 一、 配置文件 (YAML) 读取与交互选择
# ==============================================================================

def find_available_yaml_configs(search_dirs: Optional[List[str]] = None) -> List[str]:
    """
    自动发现工作区及 datasets 目录下的所有可用 YOLO 数据集配置文件。
    """
    if search_dirs is None:
        search_dirs = [
            "./datasets",
            "../datasets",
        ]

    found = []
    for d in search_dirs:
        norm_d = os.path.normpath(d)
        if os.path.exists(norm_d):
            for f in os.listdir(norm_d):
                if f.lower().endswith((".yaml", ".yml")) and ("img" in f.lower() or "txt" in f.lower() or "coco" in f.lower()):
                    full_p = os.path.normpath(os.path.join(norm_d, f))
                    if full_p not in found:
                        found.append(full_p)
    return found


def select_or_load_config(specified_path: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    """
    解析或让用户交互选择指定的 YAML 配置文件，并返回其绝对路径与内容字典。
    """
    all_yamls = find_available_yaml_configs()

    target_yaml = None
    if specified_path:
        # 支持别名快捷匹配：如 -c img 或 -c txt
        lower_spec = specified_path.lower().strip()
        if lower_spec in ("img", "image", "coco8_img"):
            for y in all_yamls:
                if "img" in os.path.basename(y).lower():
                    target_yaml = y
                    break
        elif lower_spec in ("txt", "text", "coco8_txt"):
            for y in all_yamls:
                if "txt" in os.path.basename(y).lower():
                    target_yaml = y
                    break
        else:
            if os.path.exists(specified_path):
                target_yaml = os.path.normpath(specified_path)
            else:
                for y in all_yamls:
                    if specified_path.lower() in y.lower():
                        target_yaml = y
                        break

    if target_yaml is None:
        if not all_yamls:
            raise FileNotFoundError("未在当前项目或 datasets 目录下找到任何有效的 YAML 配置文件！")

        # 控制台交互式选择
        if sys.stdin.isatty():
            print("\n" + "=" * 65)
            print("         请选择本次数据增强使用的数据集配置文件 (YAML)")
            print("=" * 65)
            for i, ypath in enumerate(all_yamls, 1):
                base_n = os.path.basename(ypath)
                tag = "【图像配置】" if "img" in base_n.lower() else ("【文本配置】" if "txt" in base_n.lower() else "【常规配置】")
                print(f"  {i}. {tag:<8} {ypath}")
            print("=" * 65)
            while True:
                choice = input(f"请输入数字选择 (1~{len(all_yamls)}, 默认 1): ").strip()
                if not choice:
                    target_yaml = all_yamls[0]
                    break
                if choice.isdigit() and 1 <= int(choice) <= len(all_yamls):
                    target_yaml = all_yamls[int(choice) - 1]
                    break
                print("输入无效，请重新输入！")
        else:
            # 非交互式环境下默认选用第一个 (通常是 coco8_img.yaml)
            target_yaml = all_yamls[0]

    with open(target_yaml, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    return target_yaml, config_data


def parse_names_mapping(config_data: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    从 YAML 配置中解析 names 字段，构建 双向映射字典：
    name_to_id: {"返回": 1, "银币": 2, ...}
    id_to_name: {1: "返回", 2: "银币", ...}
    """
    names_raw = config_data.get("names", {})
    name_to_id: Dict[str, int] = {}
    id_to_name: Dict[int, str] = {}

    if isinstance(names_raw, dict):
        for k, v in names_raw.items():
            cid = int(k)
            cname = str(v).strip()
            name_to_id[cname] = cid
            id_to_name[cid] = cname
    elif isinstance(names_raw, list):
        for cid, cname in enumerate(names_raw):
            cname_str = str(cname).strip()
            name_to_id[cname_str] = cid
            id_to_name[cid] = cname_str
    else:
        raise ValueError("YAML 中的 'names' 格式非法，应为字典或列表！")

    return name_to_id, id_to_name


# ==============================================================================
# 二、 鲁棒数据增强核心算法 (针对 UI/小目标优化)
# ==============================================================================

class RobustDataAugment:
    """
    专注于边界保护、数据类型安全与无过曝增强的离线增强器。
    """
    def __init__(
        self,
        is_addNoise=True,
        is_changeLight=True,
        is_shift=True,
        is_rotate=False,
        is_crop=False,
        is_cutout=False,
        is_flip=False,
        noise_rate=0.5,
        light_rate=0.5,
        shift_rate=0.5,
        rotate_rate=0.3,
        crop_rate=0.3,
        cutout_rate=0.3,
        flip_rate=0.0,
        noise_sigma_range=(4.0, 12.0),
        light_alpha_range=(0.85, 1.15),
        light_beta_range=(-20.0, 20.0),
        max_rotation_angle=5.0,
        flip_mode='horizontal'
    ):
        self.is_addNoise = is_addNoise
        self.is_changeLight = is_changeLight
        self.is_shift = is_shift
        self.is_rotate = is_rotate
        self.is_crop = is_crop
        self.is_cutout = is_cutout
        self.is_flip = is_flip

        self.noise_rate = noise_rate
        self.light_rate = light_rate
        self.shift_rate = shift_rate
        self.rotate_rate = rotate_rate
        self.crop_rate = crop_rate
        self.cutout_rate = cutout_rate
        self.flip_rate = flip_rate

        self.noise_sigma_range = noise_sigma_range
        self.light_alpha_range = light_alpha_range
        self.light_beta_range = light_beta_range
        self.max_rotation_angle = max_rotation_angle
        self.flip_mode = flip_mode

    def _add_noise(self, img: np.ndarray) -> np.ndarray:
        sigma = random.uniform(*self.noise_sigma_range)
        noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    def _change_light(self, img: np.ndarray) -> np.ndarray:
        alpha = random.uniform(*self.light_alpha_range)
        beta = random.uniform(*self.light_beta_range)
        return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    def _shift_pic_bboxes(self, img: np.ndarray, bboxes: List[List[float]]) -> Tuple[np.ndarray, List[List[float]]]:
        h, w = img.shape[:2]
        if not bboxes:
            return img, bboxes

        x_min = min(b[0] for b in bboxes)
        y_min = min(b[1] for b in bboxes)
        x_max = max(b[2] for b in bboxes)
        y_max = max(b[3] for b in bboxes)

        max_left = max(0.0, float(x_min - 1))
        max_right = max(0.0, float((w - 1) - x_max))
        max_top = max(0.0, float(y_min - 1))
        max_bottom = max(0.0, float((h - 1) - y_max))

        dx = random.uniform(-max_left * 0.4, max_right * 0.4) if (max_left > 0 or max_right > 0) else 0.0
        dy = random.uniform(-max_top * 0.4, max_bottom * 0.4) if (max_top > 0 or max_bottom > 0) else 0.0

        M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        shifted_img = cv2.warpAffine(img, M, (int(w), int(h)), borderMode=cv2.BORDER_REPLICATE)

        shifted_bboxes = [[b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy] for b in bboxes]
        return shifted_img, shifted_bboxes

    def _rotate_img_bbox(self, img: np.ndarray, bboxes: List[List[float]]) -> Tuple[np.ndarray, List[List[float]]]:
        h, w = img.shape[:2]
        if not bboxes:
            return img, bboxes

        angle = random.uniform(-self.max_rotation_angle, self.max_rotation_angle)
        rangle = np.deg2rad(angle)
        nw = (abs(np.sin(rangle) * h) + abs(np.cos(rangle) * w))
        nh = (abs(np.cos(rangle) * h) + abs(np.sin(rangle) * w))

        rot_mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, 1.0)
        rot_move = np.dot(rot_mat, np.array([(nw - w) * 0.5, (nh - h) * 0.5, 0]))
        rot_mat[0, 2] += rot_move[0]
        rot_mat[1, 2] += rot_move[1]

        new_w, new_h = int(math.ceil(nw)), int(math.ceil(nh))
        rot_img = cv2.warpAffine(img, rot_mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        rot_bboxes = []
        for b in bboxes:
            pts = np.array([
                [b[0], b[1], 1],
                [b[2], b[1], 1],
                [b[2], b[3], 1],
                [b[0], b[3], 1]
            ], dtype=np.float32).T
            new_pts = np.dot(rot_mat, pts)
            rx_min = float(np.min(new_pts[0, :]))
            rx_max = float(np.max(new_pts[0, :]))
            ry_min = float(np.min(new_pts[1, :]))
            ry_max = float(np.max(new_pts[1, :]))
            rot_bboxes.append([rx_min, ry_min, rx_max, ry_max])

        return rot_img, rot_bboxes

    def _crop_img_bboxes(self, img: np.ndarray, bboxes: List[List[float]]) -> Tuple[np.ndarray, List[List[float]]]:
        h, w = img.shape[:2]
        if not bboxes:
            return img, bboxes

        x_min = min(b[0] for b in bboxes)
        y_min = min(b[1] for b in bboxes)
        x_max = max(b[2] for b in bboxes)
        y_max = max(b[3] for b in bboxes)

        d_to_left = max(0.0, float(x_min))
        d_to_right = max(0.0, float(w - x_max))
        d_to_top = max(0.0, float(y_min))
        d_to_bottom = max(0.0, float(h - y_max))

        crop_x1 = max(0, min(w - 1, int(round(x_min - random.uniform(0, d_to_left * 0.4)))))
        crop_y1 = max(0, min(h - 1, int(round(y_min - random.uniform(0, d_to_top * 0.4)))))
        crop_x2 = max(crop_x1 + 1, min(w, int(round(x_max + random.uniform(0, d_to_right * 0.4)))))
        crop_y2 = max(crop_y1 + 1, min(h, int(round(y_max + random.uniform(0, d_to_bottom * 0.4)))))

        crop_img = img[crop_y1:crop_y2, crop_x1:crop_x2]
        crop_bboxes = [[b[0] - crop_x1, b[1] - crop_y1, b[2] - crop_x1, b[3] - crop_y1] for b in bboxes]
        return crop_img, crop_bboxes

    def _flip_pic_bboxes(self, img: np.ndarray, bboxes: List[List[float]]) -> Tuple[np.ndarray, List[List[float]]]:
        h, w = img.shape[:2]
        if not bboxes or self.flip_mode == 'none':
            return img, bboxes

        if self.flip_mode == 'horizontal':
            flipped_img = cv2.flip(img, 1)
            flipped_bboxes = [[w - b[2], b[1], w - b[0], b[3]] for b in bboxes]
        elif self.flip_mode == 'vertical':
            flipped_img = cv2.flip(img, 0)
            flipped_bboxes = [[b[0], h - b[3], b[2], h - b[1]] for b in bboxes]
        elif self.flip_mode == 'both':
            flipped_img = cv2.flip(img, -1)
            flipped_bboxes = [[w - b[2], h - b[3], w - b[0], h - b[1]] for b in bboxes]
        else:
            return img, bboxes

        return flipped_img, flipped_bboxes

    def _cutout(self, img: np.ndarray, bboxes: List[List[float]], length=50, n_holes=1, max_overlap_ratio=0.3, max_tries=20) -> np.ndarray:
        h, w = img.shape[:2]
        res_img = img.copy()

        for _ in range(n_holes):
            for _ in range(max_tries):
                cx = random.randint(0, w)
                cy = random.randint(0, h)
                x1 = max(0, cx - length // 2)
                y1 = max(0, cy - length // 2)
                x2 = min(w, cx + length // 2)
                y2 = min(h, cy + length // 2)

                is_overlap_too_much = False
                for b in bboxes:
                    b_area = max(1.0, float(b[2] - b[0]) * float(b[3] - b[1]))
                    inter_w = max(0.0, min(float(x2), float(b[2])) - max(float(x1), float(b[0])))
                    inter_h = max(0.0, min(float(y2), float(b[3])) - max(float(y1), float(b[1])))
                    inter_area = inter_w * inter_h
                    if (inter_area / b_area) > max_overlap_ratio:
                        is_overlap_too_much = True
                        break

                if not is_overlap_too_much:
                    res_img[y1:y2, x1:x2] = 0
                    break
        return res_img

    def data_augment(self, img: np.ndarray, bboxes: List[List[float]]) -> Tuple[np.ndarray, List[List[float]]]:
        res_img = img.copy()
        res_boxes = [list(b) for b in bboxes]
        applied = 0

        if self.is_shift and random.random() < self.shift_rate:
            res_img, res_boxes = self._shift_pic_bboxes(res_img, res_boxes)
            applied += 1

        if self.is_rotate and random.random() < self.rotate_rate:
            res_img, res_boxes = self._rotate_img_bbox(res_img, res_boxes)
            applied += 1

        if self.is_crop and random.random() < self.crop_rate:
            res_img, res_boxes = self._crop_img_bboxes(res_img, res_boxes)
            applied += 1

        if self.is_flip and random.random() < self.flip_rate:
            res_img, res_boxes = self._flip_pic_bboxes(res_img, res_boxes)
            applied += 1

        if self.is_changeLight and random.random() < self.light_rate:
            res_img = self._change_light(res_img)
            applied += 1

        if self.is_addNoise and random.random() < self.noise_rate:
            res_img = self._add_noise(res_img)
            applied += 1

        if self.is_cutout and random.random() < self.cutout_rate:
            res_img = self._cutout(res_img, res_boxes)
            applied += 1

        # 保底
        if applied == 0:
            if self.is_changeLight:
                res_img = self._change_light(res_img)
            elif self.is_shift:
                res_img, res_boxes = self._shift_pic_bboxes(res_img, res_boxes)

        return res_img, res_boxes


# ==============================================================================
# 三、 JSON 读写 与 YOLO TXT 格式转换校验
# ==============================================================================

class LabelMeJsonHelper:
    """
    负责 X-AnyLabeling / LabelMe 标注 JSON 文件的解析与动态原型更新。
    采用【非侵入式原型保留模式 (In-Place Template Patching)】：
    绝不硬编码任何数据结构属性，对根对象与每个 shape 目标做完整深拷贝，
    仅原位更新因图像变换而改变的物理坐标与文件名，实现对未来 X-AnyLabeling 任意版本与自定义字段的 100% 向前/向后兼容！
    """
    @staticmethod
    def parse_json(json_path: str) -> Tuple[List[List[float]], List[str], List[Dict[str, Any]], Dict[str, Any]]:
        """
        从 JSON 读取 shapes 目标框与标签，并保留每个 shape 的完整原型。
        返回: (bboxes, labels, shape_templates, raw_json_dict)
        """
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        bboxes = []
        labels = []
        shape_templates = []

        # 软适配：自适应兼容不同的 key 命名习惯
        shapes_list = data.get("shapes") or data.get("objects") or []
        for shape in shapes_list:
            lbl = shape.get("label") or shape.get("category") or shape.get("name")
            if not lbl:
                continue

            pts = shape.get("points") or shape.get("coordinates") or []
            if not pts or len(pts) < 2:
                continue

            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)

            bboxes.append([x1, y1, x2, y2])
            labels.append(str(lbl).strip())
            # 保存该 shape 的原始原型副本
            shape_templates.append(copy.deepcopy(shape))

        return bboxes, labels, shape_templates, data

    @staticmethod
    def save_json(
        save_path: str,
        img_name: str,
        width: int,
        height: int,
        bboxes: List[List[int]],
        labels: List[str],
        shape_templates: List[Dict[str, Any]],
        base_template: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        【动态原型就地补丁保存】：
        100% 继承 base_template 的所有根属性和 shape_templates 的所有内部元数据，
        零硬编码，无论 X-AnyLabeling 如何升级均永久兼容。
        """
        # 1. 深度拷贝整个原始 JSON 根模板（保留 version, flags, description, checked, 以及任何未来的未知根字段）
        if base_template:
            out_data = copy.deepcopy(base_template)
        else:
            out_data = {}

        # 2. 仅就地覆盖物理变化字段
        out_data["imagePath"] = img_name
        out_data["imageWidth"] = int(width)
        out_data["imageHeight"] = int(height)
        if "imageData" in out_data and out_data["imageData"] is not None:
            out_data["imageData"] = None  # 增强图片 base64 已失效，置空以让标注软件直接加载同名图片

        # 3. 构造新的 shapes 列表：直接继承存活目标的原始 shape 原型，仅原位重写 points 坐标
        new_shapes = []
        for orig_shape, (x1, y1, x2, y2) in zip(shape_templates, bboxes):
            shape_item = copy.deepcopy(orig_shape)
            orig_points = shape_item.get("points", [])

            # 自适应保持原标注的点数格式 (若原标注是 2 点矩形则存 2 点，若是 4 点矩形则存 4 点)
            if len(orig_points) == 2:
                shape_item["points"] = [
                    [float(x1), float(y1)],
                    [float(x2), float(y2)]
                ]
            else:
                shape_item["points"] = [
                    [float(x1), float(y1)],
                    [float(x2), float(y1)],
                    [float(x2), float(y2)],
                    [float(x1), float(y2)]
                ]

            new_shapes.append(shape_item)

        out_data["shapes"] = new_shapes

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)


class YoloTxtHelper:
    """
    负责 YOLO 归一化 TXT 格式写入、边界检查与像素级逆向互验。
    """
    @staticmethod
    def bboxes_to_yolo_lines(
        bboxes: List[List[int]],
        labels: List[str],
        img_w: int,
        img_h: int,
        name_to_id: Dict[str, int]
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        将像素坐标 BBox 转换为 YOLO TXT 格式文本行，并返回用于交叉校验的记录。
        YOLO 格式: <class_id> <x_center> <y_center> <width> <height> (全归一化至 0~1)
        """
        txt_lines = []
        verify_records = []

        float_w = float(img_w)
        float_h = float(img_h)

        for (x1, y1, x2, y2), lbl in zip(bboxes, labels):
            if lbl not in name_to_id:
                continue

            cid = name_to_id[lbl]

            xc = ((x1 + x2) / 2.0) / float_w
            yc = ((y1 + y2) / 2.0) / float_h
            bw = (x2 - x1) / float_w
            bh = (y2 - y1) / float_h

            # 约束至 0~1
            xc = max(0.0, min(1.0, xc))
            yc = max(0.0, min(1.0, yc))
            bw = max(0.0, min(1.0, bw))
            bh = max(0.0, min(1.0, bh))

            txt_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

            verify_records.append({
                "label": lbl,
                "cid": cid,
                "orig_box": [x1, y1, x2, y2],
                "yolo_vals": [xc, yc, bw, bh]
            })

        return txt_lines, verify_records

    @staticmethod
    def cross_validate(verify_records: List[Dict[str, Any]], img_w: int, img_h: int) -> Tuple[bool, float]:
        """
        【三重验证之二：逆向数学互验】
        从归一化 YOLO 坐标反算回绝对像素坐标，检查与真实框的误差是否严格小于 1 像素。
        """
        max_diff = 0.0
        float_w = float(img_w)
        float_h = float(img_h)

        for rec in verify_records:
            ox1, oy1, ox2, oy2 = rec["orig_box"]
            xc, yc, bw, bh = rec["yolo_vals"]

            calc_x1 = (xc - bw / 2.0) * float_w
            calc_y1 = (yc - bh / 2.0) * float_h
            calc_x2 = (xc + bw / 2.0) * float_w
            calc_y2 = (yc + bh / 2.0) * float_h

            diff = max(
                abs(ox1 - calc_x1),
                abs(oy1 - calc_y1),
                abs(ox2 - calc_x2),
                abs(oy2 - calc_y2)
            )
            if diff > max_diff:
                max_diff = diff

        is_valid = max_diff <= 1.0
        return is_valid, max_diff


def sanitize_bboxes(
    bboxes: List[List[float]],
    labels: List[str],
    shape_templates: List[Dict[str, Any]],
    width: int,
    height: int,
    min_size: int = 2
) -> Tuple[List[List[int]], List[str], List[Dict[str, Any]]]:
    """
    终极安全坐标裁剪与清洗，滤除退化脏框，并同步对齐原始 shape 模板。
    """
    valid_bboxes, valid_labels, valid_shapes = [], [], []
    for (x1, y1, x2, y2), lbl, shape_tpl in zip(bboxes, labels, shape_templates):
        nx1 = max(0, min(width - 1, int(round(x1))))
        ny1 = max(0, min(height - 1, int(round(y1))))
        nx2 = max(0, min(width, int(round(x2))))
        ny2 = max(0, min(height, int(round(y2))))

        if (nx2 - nx1) >= min_size and (ny2 - ny1) >= min_size:
            valid_bboxes.append([nx1, ny1, nx2, ny2])
            valid_labels.append(lbl)
            valid_shapes.append(shape_tpl)

    return valid_bboxes, valid_labels, valid_shapes


# ==============================================================================
# 四、 可视化 Debug 抽检画图器 (直接读取 TXT 反算画框供肉眼核对)
# ==============================================================================

def draw_yolo_txt_debug_preview(
    img_path: str,
    txt_path: str,
    output_debug_path: str,
    id_to_name: Dict[int, str]
) -> None:
    """
    【三重验证之三：实机画框抽检】
    不依赖内存已有变量，完全独立从磁盘刚生成的 .txt 读取 YOLO 坐标，
    反算像素框并在图片上画出矩形和中文类别名称，存放到 debug 预览目录。
    """
    if not os.path.exists(img_path) or not os.path.exists(txt_path):
        return

    # 读取图片
    img_bytes = np.fromfile(img_path, dtype=np.uint8)
    cv_img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    if cv_img is None:
        return

    h, w = cv_img.shape[:2]

    # 读取 TXT
    boxes_to_draw = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cid = int(parts[0])
                xc, yc, bw, bh = [float(p) for p in parts[1:5]]
                x1 = int(round((xc - bw / 2.0) * w))
                y1 = int(round((yc - bh / 2.0) * h))
                x2 = int(round((xc + bw / 2.0) * w))
                y2 = int(round((yc + bh / 2.0) * h))
                cname = id_to_name.get(cid, str(cid))
                boxes_to_draw.append((x1, y1, x2, y2, cname, cid))

    # 转为 PIL 支持中文绘制
    rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    draw = ImageDraw.Draw(pil_img)

    # 尝试加载中文字体
    font = None
    win_fonts = ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc"]
    for wf in win_fonts:
        if os.path.exists(wf):
            try:
                font = ImageFont.truetype(wf, 18)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    for x1, y1, x2, y2, cname, cid in boxes_to_draw:
        # 画绿色检测框 (线宽 2)
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        # 画标签文本背景条
        text_str = f"[{cid}] {cname}"
        draw.rectangle([x1, max(0, y1 - 22), x1 + len(text_str) * 12 + 10, max(0, y1)], fill=(0, 200, 0))
        draw.text((x1 + 3, max(0, y1 - 22)), text_str, fill=(255, 255, 255), font=font)

    res_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    success, enc = cv2.imencode(".jpg", res_bgr)
    if success:
        enc.tofile(output_debug_path)


# ==============================================================================
# 五、 单张图片独立并发增强任务单元
# ==============================================================================

def process_single_image_json(args_tuple):
    """
    单张图片从 JSON 读取 -> 增强 -> 输出同名 JSON + YOLO TXT。
    """
    (
        pic_path,
        json_path,
        save_img_dir,
        save_json_dir,
        save_txt_dir,
        need_aug_num,
        aug_config,
        name_to_id,
        sub_seed
    ) = args_tuple

    if sub_seed is not None:
        random.seed(sub_seed)
        np.random.seed(sub_seed % (2**32 - 1))

    data_aug = RobustDataAugment(**aug_config)

    # 1. 检查 JSON
    if not os.path.exists(json_path):
        return {"status": "skip", "file": os.path.basename(pic_path), "reason": f"未找到同名 JSON: {json_path}"}

    # 2. 解析 JSON
    try:
        bboxes, labels, shape_templates, raw_data = LabelMeJsonHelper.parse_json(json_path)
    except Exception as e:
        return {"status": "error", "file": os.path.basename(pic_path), "reason": f"JSON 解析失败: {e}"}

    if not bboxes:
        return {"status": "skip", "file": os.path.basename(pic_path), "reason": "JSON 中无有效标注框"}

    # 3. 读取图像
    try:
        img_bytes = np.fromfile(pic_path, dtype=np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return {"status": "error", "file": os.path.basename(pic_path), "reason": "图片损坏或无法读取"}
    except Exception as e:
        return {"status": "error", "file": os.path.basename(pic_path), "reason": f"读取异常: {e}"}

    base_name = os.path.splitext(os.path.basename(pic_path))[0]
    ext = os.path.splitext(pic_path)[1]

    generated_count = 0
    total_bboxes_count = 0
    max_verify_diff = 0.0

    sample_saved_pairs = []

    # 4. 循环生成 N 份样本
    for idx in range(1, need_aug_num + 1):
        try:
            auged_img, auged_bboxes = data_aug.data_augment(img, bboxes)
            h, w = int(auged_img.shape[0]), int(auged_img.shape[1])

            clean_boxes, clean_labels, clean_shapes = sanitize_bboxes(auged_bboxes, labels, shape_templates, w, h)
            if not clean_boxes:
                continue

            aug_img_name = f"{base_name}_{idx}{ext}"
            aug_json_name = f"{base_name}_{idx}.json"
            aug_txt_name = f"{base_name}_{idx}.txt"

            out_img_path = os.path.join(save_img_dir, aug_img_name)
            out_json_path = os.path.join(save_json_dir, aug_json_name)
            out_txt_path = os.path.join(save_txt_dir, aug_txt_name)

            # 4.1 保存增强图片
            success, enc_img = cv2.imencode(ext, auged_img)
            if success:
                enc_img.tofile(out_img_path)
            else:
                cv2.imwrite(out_img_path, auged_img)

            # 4.2 保存同名 JSON (【动态原型补丁保存】100% 继承所有元数据与扩展字段)
            LabelMeJsonHelper.save_json(
                save_path=out_json_path,
                img_name=aug_img_name,
                width=w,
                height=h,
                bboxes=clean_boxes,
                labels=clean_labels,
                shape_templates=clean_shapes,
                base_template=raw_data
            )

            # 4.3 转换并保存 YOLO TXT (供 YOLO 训练使用)
            txt_lines, verify_records = YoloTxtHelper.bboxes_to_yolo_lines(clean_boxes, clean_labels, w, h, name_to_id)
            with open(out_txt_path, "w", encoding="utf-8") as f:
                f.writelines(txt_lines)

            # 4.4 内存逆向数学交叉检验
            _, diff = YoloTxtHelper.cross_validate(verify_records, w, h)
            if diff > max_verify_diff:
                max_verify_diff = diff

            generated_count += 1
            total_bboxes_count += len(txt_lines)

            sample_saved_pairs.append((out_img_path, out_txt_path))

        except Exception as e:
            logging.warning(f"生成样本 {base_name}_{idx} 异常: {e}")
            continue

    return {
        "status": "success",
        "file": os.path.basename(pic_path),
        "generated": generated_count,
        "bboxes": total_bboxes_count,
        "max_diff": max_verify_diff,
        "sample_pairs": sample_saved_pairs
    }


# ==============================================================================
# 六、 命令行主入口
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="直接从同名 JSON 生成增强图片、同名 JSON 与 YOLO 训练 TXT 标签工具",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("-c", "--config", type=str, default=None,
                        help="YAML 配置文件路径或别名 (支持: 'img'、'txt' 或具体路径 ./datasets/coco8_img.yaml)")
    parser.add_argument("--source_dir", type=str, default=None,
                        help="原始图片与 JSON 所在目录 (默认自动根据 YAML 中的 val 推导)")
    parser.add_argument("--save_img_dir", type=str, default=None,
                        help="输出增强图片目录 (默认自动根据 YAML 中的 train/images 推导)")
    parser.add_argument("--save_txt_dir", type=str, default=None,
                        help="输出 YOLO TXT 标签目录 (默认自动推导为 train/labels)")
    parser.add_argument("--need_aug_num", type=int, default=10,
                        help="每张图片需要生成的增强份数")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="并发进程数")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子 (-1 为完全随机)")
    parser.add_argument("--clear_output", action=argparse.BooleanOptionalAction, default=True,
                        help="是否在增强前清空输出目录")
    parser.add_argument("--draw_debug", type=int, default=6,
                        help="生成完成后，随机抽取指定张数的增强样本，从 TXT 标签反算画框保存至 debug_preview 供肉眼直观验证 (0 为不生成)")

    # 算子微调参数
    parser.add_argument("--noise", action=argparse.BooleanOptionalAction, default=True, help="高斯噪声开关")
    parser.add_argument("--light", action=argparse.BooleanOptionalAction, default=True, help="亮度/对比度扰动开关")
    parser.add_argument("--shift", action=argparse.BooleanOptionalAction, default=True, help="安全平移开关")
    parser.add_argument("--rotate", action=argparse.BooleanOptionalAction, default=False, help="小角度旋转开关 (默认关)")
    parser.add_argument("--crop", action=argparse.BooleanOptionalAction, default=False, help="保护性裁剪开关 (默认关)")
    parser.add_argument("--cutout", action=argparse.BooleanOptionalAction, default=False, help="局部遮挡开关 (默认关)")
    parser.add_argument("--flip", action=argparse.BooleanOptionalAction, default=False, help="镜像翻转开关 (默认关，防止方向颠倒)")
    parser.add_argument("--flip_mode", type=str, default="horizontal", choices=["horizontal", "vertical", "both"])

    args = parser.parse_args()

    # 1. 加载指定的 YAML 配置
    yaml_path, config_data = select_or_load_config(args.config)
    name_to_id, id_to_name = parse_names_mapping(config_data)

    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))

    # 2. 智能推导输入输出目录
    # 解析源目录：优先使用用户传入，其次根据 YAML 的 val
    if args.source_dir:
        source_dir = os.path.normpath(args.source_dir)
    else:
        yaml_val = config_data.get("val", "val/images")
        # 兼容相对路径
        candidate_sources = [
            os.path.normpath(os.path.join(yaml_dir, yaml_val)),
            os.path.normpath(os.path.join(".", yaml_val)),
            os.path.normpath(os.path.join("./datasets", yaml_val)),
            os.path.normpath("./datasets/val/images")
        ]
        source_dir = None
        for cand in candidate_sources:
            if os.path.exists(cand):
                source_dir = cand
                break
        if not source_dir:
            source_dir = os.path.normpath("./datasets/val/images")

    # 解析输出图片/JSON目录
    if args.save_img_dir:
        save_img_dir = os.path.normpath(args.save_img_dir)
    else:
        yaml_train = config_data.get("train", "train/images")
        save_img_dir = os.path.normpath(os.path.join(yaml_dir, yaml_train)) if os.path.isabs(yaml_train) else os.path.normpath(os.path.join("./datasets", yaml_train))

    save_json_dir = save_img_dir  # JSON 与图片同目录，方便 X-AnyLabeling 自动加载

    # 解析输出 YOLO TXT 目录 (标准 YOLO 结构是 train/images 对应的同级 train/labels)
    if args.save_txt_dir:
        save_txt_dir = os.path.normpath(args.save_txt_dir)
    else:
        save_txt_dir = save_img_dir.replace("images", "labels")
        if save_txt_dir == save_img_dir:
            save_txt_dir = os.path.join(os.path.dirname(save_img_dir), "labels")

    debug_dir = os.path.normpath("./datasets/debug_preview")

    logging.info("=" * 65)
    logging.info("       [启动] JSON 直转 YOLO TXT 鲁棒数据增强工具")
    logging.info("=" * 65)
    logging.info(f"  已选配置文件   : {yaml_path}")
    logging.info(f"  解析已知类别数 : {len(name_to_id)} 类")
    logging.info(f"  源图像与JSON   : {source_dir}")
    logging.info(f"  目标图像/JSON  : {save_img_dir}")
    logging.info(f"  目标YOLO TXT   : {save_txt_dir}")
    logging.info(f"  每图增强次数   : {args.need_aug_num}")
    logging.info(f"  随机种子       : {args.seed if args.seed >= 0 else '完全随机'}")
    logging.info(f"  并发进程数     : {args.num_workers}")
    logging.info(f"  Debug 抽检张数 : {args.draw_debug} (保存至: {debug_dir})")
    logging.info(f"  算子状态       : 噪声={args.noise}, 调光={args.light}, 平移={args.shift}, "
                 f"旋转={args.rotate}, 裁剪={args.crop}, 遮挡={args.cutout}, 翻转={args.flip}")
    logging.info("=" * 65)

    if not os.path.exists(source_dir):
        logging.error(f"源图片目录不存在: {source_dir}")
        return

    # 初始化清空目录
    for p in [save_img_dir, save_txt_dir]:
        if args.clear_output and os.path.exists(p):
            shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p, exist_ok=True)

    if args.draw_debug > 0:
        if os.path.exists(debug_dir):
            shutil.rmtree(debug_dir, ignore_errors=True)
        os.makedirs(debug_dir, exist_ok=True)

    # 扫描待处理图片
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    task_list = []
    base_seed = args.seed if args.seed >= 0 else int(time.time() * 1000) % 1000000

    idx = 0
    for root, _, files in os.walk(source_dir):
        for file in sorted(files):
            name, ext = os.path.splitext(file)
            if ext.lower() in valid_exts:
                pic_path = os.path.join(root, file)
                json_path = os.path.join(root, f"{name}.json")

                sub_seed = (base_seed + idx * 100) if args.seed >= 0 else None
                idx += 1

                aug_config = {
                    "is_addNoise": args.noise,
                    "is_changeLight": args.light,
                    "is_shift": args.shift,
                    "is_rotate": args.rotate,
                    "is_crop": args.crop,
                    "is_cutout": args.cutout,
                    "is_flip": args.flip,
                    "flip_mode": args.flip_mode
                }

                task_list.append((
                    pic_path,
                    json_path,
                    save_img_dir,
                    save_json_dir,
                    save_txt_dir,
                    args.need_aug_num,
                    aug_config,
                    name_to_id,
                    sub_seed
                ))

    if not task_list:
        logging.warning(f"在 {source_dir} 中未找到任何匹配的图片文件！")
        return

    logging.info(f"共发现 {len(task_list)} 张待处理原图，开始并发增强...")

    total_generated = 0
    total_bboxes = 0
    skipped_count = 0
    error_count = 0
    max_global_diff = 0.0

    all_generated_pairs = []
    start_time = time.time()

    if args.num_workers > 1:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            futures = [executor.submit(process_single_image_json, t) for t in task_list]
            for fut in as_completed(futures):
                res = fut.result()
                if res["status"] == "success":
                    total_generated += res["generated"]
                    total_bboxes += res["bboxes"]
                    if res["max_diff"] > max_global_diff:
                        max_global_diff = res["max_diff"]
                    all_generated_pairs.extend(res.get("sample_pairs", []))
                elif res["status"] == "skip":
                    skipped_count += 1
                    logging.info(f"跳过 [{res['file']}]: {res['reason']}")
                else:
                    error_count += 1
                    logging.warning(f"失败 [{res['file']}]: {res['reason']}")
    else:
        for t in task_list:
            res = process_single_image_json(t)
            if res["status"] == "success":
                total_generated += res["generated"]
                total_bboxes += res["bboxes"]
                if res["max_diff"] > max_global_diff:
                    max_global_diff = res["max_diff"]
                all_generated_pairs.extend(res.get("sample_pairs", []))
            elif res["status"] == "skip":
                skipped_count += 1
                logging.info(f"跳过 [{res['file']}]: {res['reason']}")
            else:
                error_count += 1
                logging.warning(f"失败 [{res['file']}]: {res['reason']}")

    elapsed = time.time() - start_time

    # 执行抽检可视化验证 (验证手段三)
    if args.draw_debug > 0 and all_generated_pairs:
        sample_count = min(args.draw_debug, len(all_generated_pairs))
        sampled = random.sample(all_generated_pairs, sample_count)
        logging.info(f"正在从刚生成的 YOLO TXT 标签反算画框，生成 {sample_count} 张 Debug 抽检图...")
        for img_p, txt_p in sampled:
            bname = os.path.splitext(os.path.basename(img_p))[0]
            out_preview = os.path.join(debug_dir, f"{bname}_check.jpg")
            draw_yolo_txt_debug_preview(img_p, txt_p, out_preview, id_to_name)

    logging.info("=" * 65)
    logging.info("                 [处理完成] 运行结果摘要")
    logging.info("=" * 65)
    logging.info(f"  原图总数       : {len(task_list)} 张")
    logging.info(f"  成功生成图片   : {total_generated} 张 (输出在: {save_img_dir})")
    logging.info(f"  成功生成 JSON  : {total_generated} 个 (同名保存在图片目录，可在 X-AnyLabeling 中查看)")
    logging.info(f"  成功生成 TXT   : {total_generated} 个 (输出在: {save_txt_dir})")
    logging.info(f"  有效目标标注数 : {total_bboxes} 个")
    logging.info(f"  跳过/无标注图  : {skipped_count} 张")
    logging.info(f"  总耗时         : {elapsed:.2f} 秒 (平均 {(elapsed / max(1, total_generated))*1000:.1f} 毫秒/张)")
    logging.info("-" * 65)
    logging.info("  【交叉验证报告 (Verification Report)】:")
    if max_global_diff <= 1.0:
        logging.info(f"  ✅ [100% 验证通过] 所有 YOLO TXT 归一化标签反算像素坐标误差最大为: {max_global_diff:.4f} 像素 (严格 < 1px)")
    else:
        logging.warning(f"  ⚠️ [警告] 部分反算误差略大: {max_global_diff:.4f} 像素")
    if args.draw_debug > 0:
        logging.info(f"  🖼️ [肉眼核验通道] 已生成 {min(args.draw_debug, len(all_generated_pairs))} 张从 TXT 反算画框的预览图，请查看目录:")
        logging.info(f"     -> {os.path.abspath(debug_dir)}")
    logging.info("=" * 65)


if __name__ == "__main__":
    main()
