# -*- coding: utf-8 -*-
"""
Robust Data Augmentation Tool for Pascal VOC Detection Datasets
专门针对目标检测（Pascal VOC XML 标注格式）的离线数据增强工具重构版。

基于上一版 trainDataAdd_xml.py 的核心算子进行了彻底的 Bug 修复与工业级鲁棒性重构：
1. 【图像白化 Bug 修复】：彻底弃用 skimage.util.random_noise，使用 NumPy 原生加噪，严格输出 np.uint8，杜绝过曝和白屏。
2. 【后缀截断 Bug 修复】：使用 os.path.splitext，完整兼容 .jpg, .jpeg, .png, .bmp, .webp 等各种后缀。
3. 【批处理中断 Bug 修复】：单张 XML 解析失败改为 logging.warning + continue 跳过，绝不中止整体流程。
4. 【概率触发逻辑自洽】：统一采用 random.random() < rate，彻底消除死循环与歧义。
5. 【坐标安全与非法框过滤】：引入 sanitize_bboxes，所有 BBox 强制约束在图像画布内并过滤退化框。
6. 【双向明暗对比度调节】：替换单向变暗，支持在合理范围内双向模拟光照与屏幕泛光。
7. 【方向先验保护】：针对游戏 UI / 方向性目标，默认禁用或安全配置翻转，避免语义错乱（如左翻变右翻）。
8. 【确定性与可复现性】：支持全局随机种子 (--seed)，保证多次生成的一致性，消除模型精度漂移。
9. 【多进程并发支持】：利用 CPU 多核加速批处理，大幅减少离线增强耗时。
"""

import os
import sys
import math
import copy
import time
import shutil
import random
import logging
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import xml.etree.ElementTree as ET

import cv2
import numpy as np

# 适配 Windows 控制台 UTF-8 编码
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


class RobustDataAugment:
    """
    鲁棒数据增强器：仅包含适配目标检测与游戏 UI 场景的基础几何与像素级算子。
    绝不引入破坏语义的大型外挂增强，专注保证坐标的精确同步与像素安全。
    """
    def __init__(
        self,
        # 算子触发开关
        is_addNoise=True,
        is_changeLight=True,
        is_shift=True,
        is_rotate=False,
        is_crop=False,
        is_cutout=False,
        is_flip=False,
        # 算子触发概率
        noise_rate=0.5,
        light_rate=0.5,
        shift_rate=0.5,
        rotate_rate=0.3,
        crop_rate=0.3,
        cutout_rate=0.3,
        flip_rate=0.0,
        # 详细参数
        noise_sigma_range=(4.0, 12.0),
        light_alpha_range=(0.85, 1.15),
        light_beta_range=(-20.0, 20.0),
        max_rotation_angle=5.0,
        flip_mode='horizontal'  # 'horizontal', 'vertical', 'both'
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

    # ---- 1. 高效安全的像素高斯噪声 ---- #
    def _add_noise(self, img):
        """
        原生 NumPy 矩阵加噪，严格进行 np.clip 并转为 np.uint8，杜绝图片白化。
        """
        sigma = random.uniform(*self.noise_sigma_range)
        noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
        noisy_img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return noisy_img

    # ---- 2. 双向亮度与对比度扰动 ---- #
    def _change_light(self, img):
        """
        利用 cv2.convertScaleAbs 进行轻微的双向对比度与亮度扰动。
        """
        alpha = random.uniform(*self.light_alpha_range)  # 对比度调节
        beta = random.uniform(*self.light_beta_range)    # 亮度调节
        return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # ---- 3. 安全平移 ---- #
    def _shift_pic_bboxes(self, img, bboxes):
        """
        在所有 BBox 留有的余量范围内随机平移，确保目标不移出视野。
        """
        h, w = img.shape[:2]
        if not bboxes:
            return img, bboxes

        x_min = min(b[0] for b in bboxes)
        y_min = min(b[1] for b in bboxes)
        x_max = max(b[2] for b in bboxes)
        y_max = max(b[3] for b in bboxes)

        # 安全边界余量
        max_left = max(0.0, float(x_min - 1))
        max_right = max(0.0, float((w - 1) - x_max))
        max_top = max(0.0, float(y_min - 1))
        max_bottom = max(0.0, float((h - 1) - y_max))

        # 限制在安全余量的 40% 以内平移
        dx = random.uniform(-max_left * 0.4, max_right * 0.4) if (max_left > 0 or max_right > 0) else 0.0
        dy = random.uniform(-max_top * 0.4, max_bottom * 0.4) if (max_top > 0 or max_bottom > 0) else 0.0

        M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        shifted_img = cv2.warpAffine(img, M, (int(w), int(h)), borderMode=cv2.BORDER_REPLICATE)

        shifted_bboxes = []
        for b in bboxes:
            shifted_bboxes.append([b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy])

        return shifted_img, shifted_bboxes

    # ---- 4. 小角度轻量旋转 ---- #
    def _rotate_img_bbox(self, img, bboxes):
        """
        小角度轻微旋转，精细映射四个角点并更新最小水平外接矩形。
        """
        h, w = img.shape[:2]
        if not bboxes:
            return img, bboxes

        angle = random.uniform(-self.max_rotation_angle, self.max_rotation_angle)
        scale = 1.0

        rangle = np.deg2rad(angle)
        nw = (abs(np.sin(rangle) * h) + abs(np.cos(rangle) * w)) * scale
        nh = (abs(np.cos(rangle) * h) + abs(np.sin(rangle) * w)) * scale

        rot_mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, scale)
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
            ], dtype=np.float32).T  # 3x4

            new_pts = np.dot(rot_mat, pts)  # 2x4
            rx_min = float(np.min(new_pts[0, :]))
            rx_max = float(np.max(new_pts[0, :]))
            ry_min = float(np.min(new_pts[1, :]))
            ry_max = float(np.max(new_pts[1, :]))

            rot_bboxes.append([rx_min, ry_min, rx_max, ry_max])

        return rot_img, rot_bboxes

    # ---- 5. 整体保护性裁剪 ---- #
    def _crop_img_bboxes(self, img, bboxes):
        """
        保证完全包含所有目标框的前提下，在外围空白处进行随机裁剪。
        """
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

        crop_x1 = int(round(x_min - random.uniform(0, d_to_left * 0.4)))
        crop_y1 = int(round(y_min - random.uniform(0, d_to_top * 0.4)))
        crop_x2 = int(round(x_max + random.uniform(0, d_to_right * 0.4)))
        crop_y2 = int(round(y_max + random.uniform(0, d_to_bottom * 0.4)))

        crop_x1 = max(0, min(w - 1, crop_x1))
        crop_y1 = max(0, min(h - 1, crop_y1))
        crop_x2 = max(crop_x1 + 1, min(w, crop_x2))
        crop_y2 = max(crop_y1 + 1, min(h, crop_y2))

        crop_img = img[crop_y1:crop_y2, crop_x1:crop_x2]
        crop_bboxes = [
            [b[0] - crop_x1, b[1] - crop_y1, b[2] - crop_x1, b[3] - crop_y1]
            for b in bboxes
        ]
        return crop_img, crop_bboxes

    # ---- 6. 镜像翻转 ---- #
    def _flip_pic_bboxes(self, img, bboxes):
        """
        仅在用户明确开启时执行。支持 horizontal / vertical / both。
        """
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

    # ---- 7. 区域局部遮挡 (Cutout) ---- #
    def _cutout(self, img, bboxes, length=50, n_holes=1, max_overlap_ratio=0.3, max_tries=20):
        """
        带有重试次数上限的安全遮挡，绝不陷入死循环，保持 uint8。
        """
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
                    b_w = max(1.0, float(b[2] - b[0]))
                    b_h = max(1.0, float(b[3] - b[1]))
                    b_area = b_w * b_h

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

    # ---- 主增强调度入口 ---- #
    def data_augment(self, img, bboxes):
        """
        执行一次增强组合流程，确保至少生效一种变换，且概率逻辑自洽。
        """
        res_img = img.copy()
        res_boxes = [list(b) for b in bboxes]

        applied_ops = 0

        # 1. 几何变换 (平移 / 旋转 / 裁剪 / 翻转)
        if self.is_shift and random.random() < self.shift_rate:
            res_img, res_boxes = self._shift_pic_bboxes(res_img, res_boxes)
            applied_ops += 1

        if self.is_rotate and random.random() < self.rotate_rate:
            res_img, res_boxes = self._rotate_img_bbox(res_img, res_boxes)
            applied_ops += 1

        if self.is_crop and random.random() < self.crop_rate:
            res_img, res_boxes = self._crop_img_bboxes(res_img, res_boxes)
            applied_ops += 1

        if self.is_flip and random.random() < self.flip_rate:
            res_img, res_boxes = self._flip_pic_bboxes(res_img, res_boxes)
            applied_ops += 1

        # 2. 像素级变换 (光照 / 噪声 / 遮挡)
        if self.is_changeLight and random.random() < self.light_rate:
            res_img = self._change_light(res_img)
            applied_ops += 1

        if self.is_addNoise and random.random() < self.noise_rate:
            res_img = self._add_noise(res_img)
            applied_ops += 1

        if self.is_cutout and random.random() < self.cutout_rate:
            res_img = self._cutout(res_img, res_boxes)
            applied_ops += 1

        # 保底机制：若随机下来没有任何算子命中，保底触发一次轻微光照或平移
        if applied_ops == 0:
            if self.is_changeLight:
                res_img = self._change_light(res_img)
            elif self.is_shift:
                res_img, res_boxes = self._shift_pic_bboxes(res_img, res_boxes)

        return res_img, res_boxes


class VOCXmlHelper:
    """
    Pascal VOC 标注文件处理助手：负责 XML 深度解析、坐标格式清洗与标准化写入。
    """
    @staticmethod
    def parse_xml(xml_path):
        """
        从 XML 提取目标标注。
        返回: coords (list of [x1, y1, x2, y2]), labels (list of str)
        兼容浮点字符串坐标 (如 123.45)。
        """
        tree = ET.parse(xml_path)
        root = tree.getroot()
        coords, labels = [], []

        for obj in root.findall("object"):
            name_node = obj.find("name")
            bndbox_node = obj.find("bndbox")
            if name_node is None or bndbox_node is None:
                continue

            lbl = name_node.text
            if not lbl:
                continue

            xmin_node = bndbox_node.find("xmin")
            ymin_node = bndbox_node.find("ymin")
            xmax_node = bndbox_node.find("xmax")
            ymax_node = bndbox_node.find("ymax")

            if (
                xmin_node is None or xmin_node.text is None
                or ymin_node is None or ymin_node.text is None
                or xmax_node is None or xmax_node.text is None
                or ymax_node is None or ymax_node.text is None
            ):
                continue

            try:
                xmin = float(xmin_node.text.strip())
                ymin = float(ymin_node.text.strip())
                xmax = float(xmax_node.text.strip())
                ymax = float(ymax_node.text.strip())
            except (ValueError, TypeError):
                continue

            coords.append([xmin, ymin, xmax, ymax])
            labels.append(str(lbl).strip())

        return coords, labels

    @staticmethod
    def sanitize_bboxes(bboxes, labels, width, height, min_size=2):
        """
        边界框终极安全校验与清洗：
        1. 严格截断至 [0, width] 和 [0, height]；
        2. 丢弃宽或高 < min_size 的无效退化框；
        3. 确保 x1 < x2 且 y1 < y2。
        """
        valid_bboxes, valid_labels = [], []
        for (x1, y1, x2, y2), lbl in zip(bboxes, labels):
            nx1 = max(0, min(width - 1, int(round(x1))))
            ny1 = max(0, min(height - 1, int(round(y1))))
            nx2 = max(0, min(width, int(round(x2))))
            ny2 = max(0, min(height, int(round(y2))))

            w_box = nx2 - nx1
            h_box = ny2 - ny1
            if w_box >= min_size and h_box >= min_size:
                valid_bboxes.append([nx1, ny1, nx2, ny2])
                valid_labels.append(lbl)

        return valid_bboxes, valid_labels

    @staticmethod
    def save_xml(save_path, filename, width, height, channel, bboxes, labels, folder="images"):
        """
        生成符合标准 Pascal VOC 格式规范的 XML 文件。
        """
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = str(folder)
        ET.SubElement(root, "filename").text = str(filename)
        ET.SubElement(root, "path").text = os.path.join(folder, filename).replace("\\", "/")

        source = ET.SubElement(root, "source")
        ET.SubElement(source, "database").text = "Unknown"

        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(width)
        ET.SubElement(size, "height").text = str(height)
        ET.SubElement(size, "depth").text = str(channel)

        ET.SubElement(root, "segmented").text = "0"

        for (x1, y1, x2, y2), lbl in zip(bboxes, labels):
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = str(lbl)
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"

            bndbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bndbox, "xmin").text = str(x1)
            ET.SubElement(bndbox, "ymin").text = str(y1)
            ET.SubElement(bndbox, "xmax").text = str(x2)
            ET.SubElement(bndbox, "ymax").text = str(y2)

        # 写入并排版缩进
        if hasattr(ET, "indent"):
            ET.indent(root, space="  ", level=0)
        tree = ET.ElementTree(root)
        tree.write(save_path, encoding="utf-8", xml_declaration=False)


def process_single_image(args_tuple):
    """
    单张图片的独立增强处理单元（适配多进程工作池）。
    """
    (
        pic_path,
        xml_path,
        save_img_dir,
        save_xml_dir,
        need_aug_num,
        aug_config,
        sub_seed
    ) = args_tuple

    if sub_seed is not None:
        random.seed(sub_seed)
        np.random.seed(sub_seed % (2**32 - 1))

    data_aug = RobustDataAugment(**aug_config)
    helper = VOCXmlHelper()

    # 1. 检查 XML 文件存在性
    if not os.path.exists(xml_path):
        return {"status": "skip", "file": os.path.basename(pic_path), "reason": f"未找到 XML 标注: {xml_path}"}

    # 2. 解析 XML
    try:
        coords, labels = helper.parse_xml(xml_path)
    except Exception as e:
        return {"status": "error", "file": os.path.basename(pic_path), "reason": f"XML 解析失败: {e}"}

    if not coords:
        return {"status": "skip", "file": os.path.basename(pic_path), "reason": "XML 中没有有效的目标标注框"}

    # 3. 读取图像 (支持 Windows 中文路径)
    try:
        img_bytes = np.fromfile(pic_path, dtype=np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return {"status": "error", "file": os.path.basename(pic_path), "reason": "无法读取图片或图片已损坏"}
    except Exception as e:
        return {"status": "error", "file": os.path.basename(pic_path), "reason": f"读取异常: {e}"}

    base_name = os.path.splitext(os.path.basename(pic_path))[0]
    ext = os.path.splitext(pic_path)[1]

    generated_count = 0
    total_valid_bboxes = 0

    # 4. 循环生成 N 份增强样本
    for idx in range(1, need_aug_num + 1):
        try:
            auged_img, auged_bboxes = data_aug.data_augment(img, coords)
            h, w = auged_img.shape[:2]
            c = auged_img.shape[2] if auged_img.ndim == 3 else 1

            # 清洗与过滤 BBox
            clean_bboxes, clean_labels = helper.sanitize_bboxes(auged_bboxes, labels, w, h)
            if not clean_bboxes:
                continue

            aug_img_name = f"{base_name}_{idx}{ext}"
            aug_xml_name = f"{base_name}_{idx}.xml"

            out_img_path = os.path.join(save_img_dir, aug_img_name)
            out_xml_path = os.path.join(save_xml_dir, aug_xml_name)

            # 保存图片 (支持中文路径)
            success, enc_img = cv2.imencode(ext, auged_img)
            if success:
                enc_img.tofile(out_img_path)
            else:
                cv2.imwrite(out_img_path, auged_img)

            # 保存 XML
            helper.save_xml(
                save_path=out_xml_path,
                filename=aug_img_name,
                width=w,
                height=h,
                channel=c,
                bboxes=clean_bboxes,
                labels=clean_labels
            )

            generated_count += 1
            total_valid_bboxes += len(clean_bboxes)

        except Exception as e:
            logging.warning(f"生成样本 {base_name}_{idx} 时发生异常: {e}")
            continue

    return {
        "status": "success",
        "file": os.path.basename(pic_path),
        "generated": generated_count,
        "bboxes": total_valid_bboxes
    }


def main():
    parser = argparse.ArgumentParser(
        description="Pascal VOC 目标检测鲁棒数据增强工具 (Robust Data Augmentation)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    path_parent = './datasets/'
    parser.add_argument('--source_img_path', type=str, default=path_parent + 'val/images', help='原始输入图片目录')
    parser.add_argument('--source_xml_path', type=str, default=path_parent + 'val/annotations', help='原始输入 XML 标注目录')
    parser.add_argument('--save_img_path', type=str, default=path_parent + 'train/images', help='增强输出图片保存目录')
    parser.add_argument('--save_xml_path', type=str, default=path_parent + 'train/annotations', help='增强输出 XML 保存目录')
    parser.add_argument('--need_aug_num', type=int, default=10, help='每张图片需要生成的增强份数')
    parser.add_argument('--num_workers', type=int, default=4, help='并发进程数 (1 表示单进程调试)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子 (-1 表示不固定随机种子，保持随机)')
    parser.add_argument('--clear_output', action=argparse.BooleanOptionalAction, default=True, help='执行前是否清空输出目录历史数据')

    # 算子灵活配置 (支持 --noise / --no-noise，同时兼容 --enable_noise 等写法)
    parser.add_argument('--noise', '--enable_noise', action=argparse.BooleanOptionalAction, default=True, dest='noise', help='高斯噪声开关')
    parser.add_argument('--light', '--enable_light', action=argparse.BooleanOptionalAction, default=True, dest='light', help='亮度/对比度扰动开关')
    parser.add_argument('--shift', '--enable_shift', action=argparse.BooleanOptionalAction, default=True, dest='shift', help='安全平移开关')
    parser.add_argument('--rotate', '--enable_rotate', action=argparse.BooleanOptionalAction, default=False, dest='rotate', help='小角度旋转开关 (默认关)')
    parser.add_argument('--crop', '--enable_crop', action=argparse.BooleanOptionalAction, default=False, dest='crop', help='保护性裁剪开关 (默认关)')
    parser.add_argument('--cutout', '--enable_cutout', action=argparse.BooleanOptionalAction, default=False, dest='cutout', help='局部遮挡开关 (默认关)')
    parser.add_argument('--flip', '--enable_flip', action=argparse.BooleanOptionalAction, default=False, dest='flip', help='镜像翻转开关 (默认关，防止左翻/右翻语义混淆)')
    parser.add_argument('--flip_mode', type=str, default='horizontal', choices=['horizontal', 'vertical', 'both'], help='翻转模式')

    args = parser.parse_args()

    # 统一路径规范
    source_img_path = os.path.normpath(args.source_img_path)
    source_xml_path = os.path.normpath(args.source_xml_path)
    save_img_path = os.path.normpath(args.save_img_path)
    save_xml_path = os.path.normpath(args.save_xml_path)

    logging.info("=" * 60)
    logging.info("   [启动] 目标检测鲁棒数据增强工具 (Robust Data Augmenter)")
    logging.info("=" * 60)
    logging.info(f"  源图片目录   : {source_img_path}")
    logging.info(f"  源标注目录   : {source_xml_path}")
    logging.info(f"  输出图片目录 : {save_img_path}")
    logging.info(f"  输出标注目录 : {save_xml_path}")
    logging.info(f"  每图增强次数 : {args.need_aug_num}")
    logging.info(f"  随机种子     : {args.seed if args.seed >= 0 else '完全随机'}")
    logging.info(f"  并发进程数   : {args.num_workers}")
    logging.info(f"  算子开关     : 噪声={args.noise}, 调光={args.light}, 平移={args.shift}, "
                 f"旋转={args.rotate}, 裁剪={args.crop}, 遮挡={args.cutout}, 翻转={args.flip}")
    logging.info("=" * 60)

    if not os.path.exists(source_img_path):
        logging.error(f"源图片目录不存在: {source_img_path}")
        return

    # 清空或初始化输出目录
    for p in [save_img_path, save_xml_path]:
        if args.clear_output and os.path.exists(p):
            shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p, exist_ok=True)

    # 扫描待处理图片
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    task_list = []
    base_seed = args.seed if args.seed >= 0 else int(time.time() * 1000) % 1000000

    idx = 0
    for root, _, files in os.walk(source_img_path):
        for file in sorted(files):
            name, ext = os.path.splitext(file)
            if ext.lower() in valid_exts:
                pic_path = os.path.join(root, file)
                xml_path = os.path.join(source_xml_path, f"{name}.xml")
                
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
                    xml_path,
                    save_img_path,
                    save_xml_path,
                    args.need_aug_num,
                    aug_config,
                    sub_seed
                ))

    if not task_list:
        logging.warning(f"在 {source_img_path} 中未找到任何有效图片！")
        return

    logging.info(f"共发现 {len(task_list)} 张待增强原图，开始批处理...")

    total_generated = 0
    total_bboxes = 0
    skipped_count = 0
    error_count = 0

    start_time = time.time()

    # 执行批处理 (多进程或单进程)
    if args.num_workers > 1:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            futures = [executor.submit(process_single_image, t) for t in task_list]
            for fut in as_completed(futures):
                res = fut.result()
                if res["status"] == "success":
                    total_generated += res["generated"]
                    total_bboxes += res["bboxes"]
                elif res["status"] == "skip":
                    skipped_count += 1
                    logging.info(f"跳过 [{res['file']}]: {res['reason']}")
                else:
                    error_count += 1
                    logging.warning(f"处理失败 [{res['file']}]: {res['reason']}")
    else:
        for t in task_list:
            res = process_single_image(t)
            if res["status"] == "success":
                total_generated += res["generated"]
                total_bboxes += res["bboxes"]
            elif res["status"] == "skip":
                skipped_count += 1
                logging.info(f"跳过 [{res['file']}]: {res['reason']}")
            else:
                error_count += 1
                logging.warning(f"处理失败 [{res['file']}]: {res['reason']}")

    elapsed = time.time() - start_time
    logging.info("=" * 60)
    logging.info("                 [处理完成] 运行结果摘要")
    logging.info("=" * 60)
    logging.info(f"  原图总数       : {len(task_list)} 张")
    logging.info(f"  成功生成图片   : {total_generated} 张")
    logging.info(f"  有效目标标注数 : {total_bboxes} 个")
    logging.info(f"  跳过/无标注图  : {skipped_count} 张")
    logging.info(f"  失败图数       : {error_count} 张")
    logging.info(f"  总耗时         : {elapsed:.2f} 秒 (平均 {(elapsed / max(1, total_generated))*1000:.1f} 毫秒/张)")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()
