import os
import cv2
import json
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import argparse
import shutil

# --- Helper Functions for Annotation Transformation --- #
#           python tools2/Mosaic.py --i=datasets/val/images --out=datasets/train --n 15
def get_image_and_annotations(image_path, annotation_dir):
    """Loads an image and its corresponding annotation JSON file."""
    try:
        img = Image.open(image_path).convert('RGB')
        annotation_filename = os.path.splitext(os.path.basename(image_path))[0] + '.json'
        annotation_path = os.path.join(annotation_dir, annotation_filename)
        if not os.path.exists(annotation_path):
            print(f"Warning: Annotation file not found for {image_path}, skipping.")
            return None, None
        with open(annotation_path, 'r', encoding='utf-8') as f:
            annotations = json.load(f)
        return img, annotations
    except Exception as e:
        print(f"Error loading image or annotation for {image_path}: {e}")
        return None, None

def save_augmented_data(output_image_path, output_annotation_path, augmented_image, augmented_annotations):
    """Saves the augmented image and its new annotation file."""
    try:
        augmented_image.save(output_image_path)
        with open(output_annotation_path, 'w') as f:
            json.dump(augmented_annotations, f, indent=2)
    except Exception as e:
        print(f"Error saving augmented data for {output_image_path}: {e}")


def transform_points(points, M, new_width, new_height):
    """Transforms bounding box points using an affine transformation matrix M."""
    transformed_points = []
    for x, y in points:
        transformed_x = M[0, 0] * x + M[0, 1] * y + M[0, 2]
        transformed_y = M[1, 0] * x + M[1, 1] * y + M[1, 2]
        # Clamp points to be within the new image boundaries
        transformed_x = max(0, min(transformed_x, new_width -1))
        transformed_y = max(0, min(transformed_y, new_height -1))
        transformed_points.append([transformed_x, transformed_y])
    return transformed_points

# --- Augmentation Functions --- #

def augment_rotate(image, annotations, angle_range=(-0.5, 0.5)):
    """Rotates an image and its annotations."""
    angle = random.uniform(angle_range[0], angle_range[1])
    width, height = image.size
    center_x, center_y = width / 2, height / 2

    # Get rotation matrix
    M = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)

    # Calculate new bounding box for the rotated image
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))

    # Adjust rotation matrix to account for translation
    M[0, 2] += (new_width / 2) - center_x
    M[1, 2] += (new_height / 2) - center_y

    # Perform the rotation
    rotated_image_np = cv2.warpAffine(np.array(image), M, (new_width, new_height), borderValue=(128,128,128)) # Gray padding
    rotated_image = Image.fromarray(rotated_image_np)

    new_annotations = annotations.copy()
    new_annotations['imagePath'] = 'rotated_' + annotations['imagePath'] # Placeholder, will be updated later
    new_annotations['imageWidth'] = new_width
    new_annotations['imageHeight'] = new_height
    new_shapes = []
    for shape in annotations.get('shapes', []):
        new_shape = shape.copy()
        original_points = shape['points']
        # Ensure points are in [x, y] format
        if not all(isinstance(p, list) and len(p) == 2 for p in original_points):
            print(f"Warning: Skipping shape with malformed points in rotate: {original_points}")
            continue

        transformed_shape_points = transform_points(original_points, M, new_width, new_height)

        # Check if the bounding box is still valid (e.g., not collapsed)
        min_x = min(p[0] for p in transformed_shape_points)
        max_x = max(p[0] for p in transformed_shape_points)
        min_y = min(p[1] for p in transformed_shape_points)
        max_y = max(p[1] for p in transformed_shape_points)

        if max_x > min_x and max_y > min_y: # Basic check for validity
            new_shape['points'] = transformed_shape_points
            new_shapes.append(new_shape)
        else:
            print(f"Warning: Rotated bounding box for '{shape.get('label', 'unknown')}' became invalid and was removed.")

    new_annotations['shapes'] = new_shapes
    return rotated_image, new_annotations

def augment_translate(image, annotations, translate_ratio_range=(-0.0025, 0.0025)):
    """Translates an image and its annotations."""
    width, height = image.size
    tx = random.uniform(translate_ratio_range[0], translate_ratio_range[1]) * width
    ty = random.uniform(translate_ratio_range[0], translate_ratio_range[1]) * height

    M = np.float32([[1, 0, tx],
                    [0, 1, ty]])

    translated_image_np = cv2.warpAffine(np.array(image), M, (width, height), borderValue=(128,128,128))
    translated_image = Image.fromarray(translated_image_np)

    new_annotations = annotations.copy()
    new_annotations['imagePath'] = 'translated_' + annotations['imagePath']
    new_shapes = []
    for shape in annotations.get('shapes', []):
        new_shape = shape.copy()
        original_points = shape['points']
        if not all(isinstance(p, list) and len(p) == 2 for p in original_points):
            print(f"Warning: Skipping shape with malformed points in translate: {original_points}")
            continue

        transformed_shape_points = []
        valid_bbox = True
        for x, y in original_points:
            new_x = x + tx
            new_y = y + ty
            # Check if points are outside image boundaries after translation
            if not (0 <= new_x < width and 0 <= new_y < height):
                # For simplicity, if any part of the bbox goes out, we might discard it or clip it.
                # Here, we'll try to keep it but it might be fully outside.
                # A more robust solution would clip the bbox to image boundaries.
                pass # Points can be outside, YOLO format handles this by clipping or ignoring.
            transformed_shape_points.append([new_x, new_y])

        # Check if the bounding box is still valid (e.g., not collapsed or entirely outside)
        # This check needs to be more robust for YOLO (e.g., ensuring some overlap with the image)
        min_x_t = min(p[0] for p in transformed_shape_points)
        max_x_t = max(p[0] for p in transformed_shape_points)
        min_y_t = min(p[1] for p in transformed_shape_points)
        max_y_t = max(p[1] for p in transformed_shape_points)

        # A simple check: if the bbox is completely outside, discard it.
        # More sophisticated: calculate IoU with image boundaries.
        if not (max_x_t < 0 or min_x_t >= width or max_y_t < 0 or min_y_t >= height):
            new_shape['points'] = transformed_shape_points
            new_shapes.append(new_shape)
        else:
            print(f"Warning: Translated bounding box for '{shape.get('label', 'unknown')}' moved outside image and was removed.")

    new_annotations['shapes'] = new_shapes
    return translated_image, new_annotations

def augment_brightness(image, annotations, factor_range=(0.8, 1.2)):
    """Changes the brightness of an image."""
    factor = random.uniform(factor_range[0], factor_range[1])
    enhancer = ImageEnhance.Brightness(image)
    brightened_image = enhancer.enhance(factor)
    new_annotations = annotations.copy()
    new_annotations['imagePath'] = 'brightened_' + annotations['imagePath']
    # Brightness does not change geometry, so annotations remain the same
    return brightened_image, new_annotations

# Gaussian blur，radius_range=(0.2, 1)，核 0.3 * 6 + 1 = 3
def augment_gaussian_blur(image, annotations, radius_range=(0.2, 1.2)):
    """Applies Gaussian blur to an image."""
    radius = random.uniform(radius_range[0], radius_range[1])
    blurred_image = image.filter(ImageFilter.GaussianBlur(radius))
    new_annotations = annotations.copy()
    new_annotations['imagePath'] = 'blurred_' + annotations['imagePath']
    # Blur does not change geometry
    return blurred_image, new_annotations

def _validate_main_image_quadrant(shapes, quad_x1, quad_y1, quad_x2, quad_y2):
    """
    Validates if a quadrant from the main image is suitable.
    1. No labels are cut by the quadrant boundaries.
    2. At least one label is fully contained within the quadrant.
    """
    labels_fully_contained = 0
    any_label_cut = False
    if not shapes:
        return False # Must contain at least one label

    for shape in shapes:
        original_points = shape.get('points')
        if not original_points or not isinstance(original_points, list) or \
           not all(isinstance(p, list) and len(p) == 2 and \
                   isinstance(p[0], (int, float)) and isinstance(p[1], (int, float)) \
                   for p in original_points):
            continue # Skip malformed shapes

        xs = [p[0] for p in original_points]
        ys = [p[1] for p in original_points]
        if not xs or not ys: continue

        obj_min_x, obj_min_y = min(xs), min(ys)
        obj_max_x, obj_max_y = max(xs), max(ys)

        # Check for intersection with the quadrant
        inter_x1 = max(obj_min_x, quad_x1)
        inter_y1 = max(obj_min_y, quad_y1)
        inter_x2 = min(obj_max_x, quad_x2)
        inter_y2 = min(obj_max_y, quad_y2)

        if (inter_x1 < inter_x2) and (inter_y1 < inter_y2): # If label intersects the quadrant
            # Check if the label is fully contained within the quadrant
            is_fully_within_quad = (obj_min_x >= quad_x1 and obj_min_y >= quad_y1 and \
                                    obj_max_x <= quad_x2 and obj_max_y <= quad_y2)
            if is_fully_within_quad:
                labels_fully_contained += 1
            else:
                # Label intersects but is not fully contained, meaning it's cut by quadrant boundary
                any_label_cut = True
                break # This quadrant is invalid as it cuts a label

    if any_label_cut:
        return False # A label was cut
    return labels_fully_contained > 0 # Valid if no labels cut AND at least one is fully contained

def augment_mosaic(images_annotations_list, output_size=(640, 640), main_image_index=None):
    """Creates a mosaic from 4 images and their annotations, with enhanced logic.

    1.  The main image is randomly chosen (if not specified) and a random split point is selected.
    2.  The largest quadrant from this split is kept from the main image.
    3.  The mosaic canvas uses the same split point, but its four quadrants are shuffled.
    4.  The kept patch from the main image is placed into the largest area of the shuffled mosaic quadrants.
    5.  The remaining three mosaic quadrants are filled by cropping corresponding-sized regions
        from the other three images.
    6.  Annotations are transformed and clipped to their final regions.
    """
    if len(images_annotations_list) != 4:
        print("错误：Mosaic 增强需要 4 张图像。")
        return None, None

    output_img = Image.new('RGB', output_size, (128, 128, 128))  # 灰色背景
    mosaic_w, mosaic_h = output_size

    new_total_annotations = {
        "version": images_annotations_list[0][1]["version"],  # 使用第一张图像的版本
        "flags": {},
        "shapes": [],
        "imagePath": "mosaic_augmented_image.jpg",  # 占位符，稍后更新
        "imageData": None,
        "imageHeight": mosaic_h, # 将在确定最终mosaic尺寸后更新
        "imageWidth": mosaic_w,  # 将在确定最终mosaic尺寸后更新
        "description": "Enhanced mosaic augmented image"
    }

    # Helper function to check if a crop cuts any labels
    def _is_label_cut_by_crop(label_shapes_on_original_img,
                              crop_x1_on_scaled_img, crop_y1_on_scaled_img,
                              crop_x2_on_scaled_img, crop_y2_on_scaled_img,
                              scale_factor_x, scale_factor_y):
        """
        Checks if any label in label_shapes_on_original_img is cut by the proposed crop.
        - label_shapes_on_original_img: List of shapes with points relative to the original image.
        - crop_x1/y1/x2/y2_on_scaled_img: Crop coordinates on the (potentially) scaled image.
        - scale_factor_x/y: Scale factors applied to the original image to get the scaled image.
        """
        for shape in label_shapes_on_original_img:
            original_points = shape.get('points')
            if not original_points or not isinstance(original_points, list) or \
               not all(isinstance(p, list) and len(p) == 2 and \
                       isinstance(p[0], (int, float)) and isinstance(p[1], (int, float)) \
                       for p in original_points):
                continue
            if not original_points: 
                continue

            scaled_label_points = [[p[0] * scale_factor_x, p[1] * scale_factor_y] for p in original_points]

            if not scaled_label_points: continue

            xs = [p[0] for p in scaled_label_points]
            ys = [p[1] for p in scaled_label_points]
            if not xs or not ys: continue

            label_min_x_scaled = min(xs)
            label_min_y_scaled = min(ys)
            label_max_x_scaled = max(xs)
            label_max_y_scaled = max(ys)

            inter_x1 = max(label_min_x_scaled, crop_x1_on_scaled_img)
            inter_y1 = max(label_min_y_scaled, crop_y1_on_scaled_img)
            inter_x2 = min(label_max_x_scaled, crop_x2_on_scaled_img)
            inter_y2 = min(label_max_y_scaled, crop_y2_on_scaled_img)

            intersects = (inter_x1 < inter_x2) and (inter_y1 < inter_y2)

            if intersects:
                is_fully_contained = (label_min_x_scaled >= crop_x1_on_scaled_img and
                                      label_min_y_scaled >= crop_y1_on_scaled_img and
                                      label_max_x_scaled <= crop_x2_on_scaled_img and
                                      label_max_y_scaled <= crop_y2_on_scaled_img)
                if not is_fully_contained:
                    return True # Label is cut
        return False # No labels are cut

    # 1. 选择主图像
    if main_image_index is None:
        main_image_index = 0#random.randint(0, 3)
    
    main_img_ann_tuple = images_annotations_list.pop(main_image_index)
    other_imgs_anns_list = images_annotations_list # 剩下的三张图片

    main_img, main_ann = main_img_ann_tuple
    main_w, main_h = main_img.size

    # 更新 mosaic 尺寸以匹配主图像，如果 output_size 更大
    # 或者，如果希望 mosaic 总是 output_size，则需要缩放主图像及其内容
    # 为了简化，我们假设 output_size 是期望的最终尺寸，并且主图像内容会适应这个尺寸
    # 如果主图像比 output_size 小，我们实际上是在一个更大的画布上操作
    # 如果主图像比 output_size 大，我们实际上是在一个更小的画布上操作，这可能导致裁剪
    # 当前代码逻辑是 output_img 使用 output_size 初始化，后续粘贴操作会基于此
    # 我们将分割点基于 main_w, main_h，然后将这些区域粘贴到 output_img 上

    # 1.1 被增强图像，随机选择分割点。
    # 分割点必须在图像内部，但不能太靠近边缘，以确保有意义的四分区域
    # 例如，分割点在图像宽高的 [0.25, 0.75] 范围内
    min_split_x = int(main_w * 0.25)
    max_split_x = int(main_w * 0.75)
    min_split_y = int(main_h * 0.25)
    max_split_y = int(main_h * 0.75)

    # 确保 min < max，以防图像过小
    split_x = random.randint(min_split_x, max_split_x) if max_split_x > min_split_x else main_w // 2
    split_y = random.randint(min_split_y, max_split_y) if max_split_y > min_split_y else main_h // 2

    # 主图像的四个象限坐标 (x1, y1, x2, y2)
    main_quadrants_coords = [
        (0, 0, split_x, split_y),             # 左上 (TL)
        (split_x, 0, main_w, split_y),        # 右上 (TR)
        (0, split_y, split_x, main_h),        # 左下 (BL)
        (split_x, split_y, main_w, main_h)    # 右下 (BR)
    ]
    main_quadrant_areas = [(q[2]-q[0]) * (q[3]-q[1]) for q in main_quadrants_coords]

    # 1.2 用1分割的保留面积最大区域的图像。
    largest_main_quadrant_idx = np.argmax(main_quadrant_areas)
    kept_main_quadrant_coords = main_quadrants_coords[largest_main_quadrant_idx]
    # 1.1 被增强图像，随机选择分割点，并确保选定的保留区域有效。
    max_main_quad_attempts = 50 # Max attempts to find a valid main quadrant
    found_valid_main_quadrant = False
    kept_main_quadrant_coords = None # Initialize
    for attempt in range(max_main_quad_attempts):
        min_split_x_ratio, max_split_x_ratio = 0.25, 0.75
        min_split_y_ratio, max_split_y_ratio = 0.25, 0.75

        # Ensure split ratios make sense for image dimensions
        actual_min_split_x = int(main_w * min_split_x_ratio)
        actual_max_split_x = int(main_w * max_split_x_ratio)
        actual_min_split_y = int(main_h * min_split_y_ratio)
        actual_max_split_y = int(main_h * max_split_y_ratio)

        if not (actual_max_split_x > actual_min_split_x and actual_max_split_y > actual_min_split_y) :
            split_x = main_w // 2
            split_y = main_h // 2
        else:
            split_x = random.randint(actual_min_split_x, actual_max_split_x)
            split_y = random.randint(actual_min_split_y, actual_max_split_y)

        main_quadrants_coords_options = [
            (0, 0, split_x, split_y),             # 左上 (TL)
            (split_x, 0, main_w, split_y),        # 右上 (TR)
            (0, split_y, split_x, main_h),        # 左下 (BL)
            (split_x, split_y, main_w, main_h)    # 右下 (BR)
        ]
        
        valid_quadrants_options = []
        for q_coords in main_quadrants_coords_options:
            q_w = q_coords[2] - q_coords[0]
            q_h = q_coords[3] - q_coords[1]
            if q_w > 0 and q_h > 0: # Ensure quadrant has positive area
                 if _validate_main_image_quadrant(main_ann.get('shapes', []), *q_coords):
                    valid_quadrants_options.append(q_coords)
        
        if valid_quadrants_options:
            areas = [(q[2]-q[0]) * (q[3]-q[1]) for q in valid_quadrants_options]
            kept_main_quadrant_coords = valid_quadrants_options[np.argmax(areas)]
            found_valid_main_quadrant = True
            break # Found a valid quadrant

    if not found_valid_main_quadrant:
        print(f"Warning: Could not find a valid main image quadrant for {main_ann.get('imagePath', 'unknown')} after {max_main_quad_attempts} attempts. Proceeding with the largest quadrant by area, which may cut labels or not contain any.")
        # Fallback: use the original logic of just picking the largest, without validation
        split_x = main_w // 2 # Default split if loop failed early
        split_y = main_h // 2
        main_quadrants_coords_fallback = [
            (0, 0, split_x, split_y), (split_x, 0, main_w, split_y),
            (0, split_y, split_x, main_h), (split_x, split_y, main_w, main_h)
        ]
        positive_area_quadrants = []
        for q_coords in main_quadrants_coords_fallback:
            q_w = q_coords[2] - q_coords[0]
            q_h = q_coords[3] - q_coords[1]
            if q_w > 0 and q_h > 0:
                positive_area_quadrants.append(q_coords)
        
        if not positive_area_quadrants:
            print(f"Error: Main image {main_ann.get('imagePath', 'unknown')} resulted in no valid positive-area quadrants for fallback. Skipping mosaic for this set.")
            return None, None
        
        main_quadrant_areas_fallback = [(q[2]-q[0])*(q[3]-q[1]) for q in positive_area_quadrants]
        kept_main_quadrant_coords = positive_area_quadrants[np.argmax(main_quadrant_areas_fallback)]

    if kept_main_quadrant_coords is None or not (kept_main_quadrant_coords[2] > kept_main_quadrant_coords[0] and kept_main_quadrant_coords[3] > kept_main_quadrant_coords[1]):
        print(f"Error: Invalid kept_main_quadrant_coords for {main_ann.get('imagePath', 'unknown')}. Skipping mosaic for this set.")
        return None, None
    kq_x1, kq_y1, kq_x2, kq_y2 = kept_main_quadrant_coords
    kept_patch_from_main = main_img.crop(kept_main_quadrant_coords)
    kept_patch_w = kept_patch_from_main.width
    kept_patch_h = kept_patch_from_main.height

    # 2. Mosaic图像也选择和1一样的分割点，但拼接的四个象限打乱。
    # Mosaic 画布的分割点 (相对于 output_size)
    # 为了保持与主图像分割的比例，如果 output_size 与 main_img.size 不同，需要调整分割点
    # 但题目要求“一样的分割点”，这里理解为分割后各区域的相对大小关系保持一致
    # 如果 output_size 和 main_img.size 不同，直接使用 main_img 的 split_x, split_y 会导致比例失调
    # 因此，我们假设 output_size 就是最终 mosaic 的尺寸，并且它应该与主图像的尺寸相关
    # 为了简化，我们让 mosaic 画布的分割点与主图像的分割点在数值上相同，
    # 这意味着如果 output_size != main_img.size, 视觉效果上分割比例会不同。
    # 一个更鲁棒的做法是按比例计算 mosaic_split_x, mosaic_split_y
    mosaic_split_x = int((split_x / main_w) * mosaic_w)
    mosaic_split_y = int((split_y / main_h) * mosaic_h)

    mosaic_quadrants_definitions = [
        {'id': 0, 'coords': (0, 0, mosaic_split_x, mosaic_split_y), 'area': mosaic_split_x * mosaic_split_y, 'pos': (0,0)}, # 左上
        {'id': 1, 'coords': (mosaic_split_x, 0, mosaic_w, mosaic_split_y), 'area': (mosaic_w - mosaic_split_x) * mosaic_split_y, 'pos': (mosaic_split_x, 0)}, # 右上
        {'id': 2, 'coords': (0, mosaic_split_y, mosaic_split_x, mosaic_h), 'area': mosaic_split_x * (mosaic_h - mosaic_split_y), 'pos': (0, mosaic_split_y)}, # 左下
        {'id': 3, 'coords': (mosaic_split_x, mosaic_split_y, mosaic_w, mosaic_h), 'area': (mosaic_w - mosaic_split_x) * (mosaic_h - mosaic_split_y), 'pos': (mosaic_split_x, mosaic_split_y)}  # 右下
    ]

    # 打乱象限顺序进行粘贴
    shuffled_mosaic_quadrant_indices = list(range(4))
    random.shuffle(shuffled_mosaic_quadrant_indices)

    # 找出打乱后 Mosaic 中面积最大的区域，用于放置主图像的保留块
    shuffled_areas = [mosaic_quadrants_definitions[i]['area'] for i in shuffled_mosaic_quadrant_indices]
    target_mosaic_quadrant_for_main_idx_in_shuffled = np.argmax(shuffled_areas)
    
    # 获取这个最大区域在原始定义中的索引，以及它的坐标和粘贴位置
    original_idx_of_largest_shuffled_quad = shuffled_mosaic_quadrant_indices[target_mosaic_quadrant_for_main_idx_in_shuffled]
    largest_mosaic_quad_def = mosaic_quadrants_definitions[original_idx_of_largest_shuffled_quad]
    
    paste_pos_for_kept_patch = largest_mosaic_quad_def['pos']
    target_w_for_kept_patch = largest_mosaic_quad_def['coords'][2] - largest_mosaic_quad_def['coords'][0]
    target_h_for_kept_patch = largest_mosaic_quad_def['coords'][3] - largest_mosaic_quad_def['coords'][1]

    # 3. 将2得到的图像 (kept_patch_from_main)，放入3中最大面积的区域。
    # 需要将 kept_patch_from_main 缩放到 target_w_for_kept_patch, target_h_for_kept_patch
    resized_kept_patch = kept_patch_from_main.resize((target_w_for_kept_patch, target_h_for_kept_patch), Image.LANCZOS)
    output_img.paste(resized_kept_patch, paste_pos_for_kept_patch)

    # 处理主图像保留区域的标注
    scale_x_main_patch = target_w_for_kept_patch / kept_patch_w if kept_patch_w > 0 else 1
    scale_y_main_patch = target_h_for_kept_patch / kept_patch_h if kept_patch_h > 0 else 1

    for shape in main_ann.get('shapes', []):
        original_points = shape['points']
        if not original_points or not all(isinstance(p, list) and len(p) == 2 for p in original_points):
            continue
        
        xs = [p[0] for p in original_points]
        ys = [p[1] for p in original_points]
        obj_min_x, obj_min_y, obj_max_x, obj_max_y = min(xs), min(ys), max(xs), max(ys)

        # 检查标注是否在主图像的原始保留区域内 (kq_x1, kq_y1, kq_x2, kq_y2)
        # 计算交集区域
        inter_x1 = max(obj_min_x, kq_x1)
        inter_y1 = max(obj_min_y, kq_y1)
        inter_x2 = min(obj_max_x, kq_x2)
        inter_y2 = min(obj_max_y, kq_y2)

        if inter_x2 > inter_x1 and inter_y2 > inter_y1: # 如果有交集
            # 转换到保留区域的局部坐标 (相对于 kept_patch_from_main 的左上角)
            obj_min_x_local = inter_x1 - kq_x1
            obj_min_y_local = inter_y1 - kq_y1
            obj_max_x_local = inter_x2 - kq_x1
            obj_max_y_local = inter_y2 - kq_y1

            # 根据缩放比例调整坐标 (从 kept_patch_from_main 到 resized_kept_patch)
            obj_min_x_scaled = obj_min_x_local * scale_x_main_patch
            obj_min_y_scaled = obj_min_y_local * scale_y_main_patch
            obj_max_x_scaled = obj_max_x_local * scale_x_main_patch
            obj_max_y_scaled = obj_max_y_local * scale_y_main_patch

            # 转换到 Mosaic 图像的全局坐标 (相对于 output_img 的左上角)
            final_min_x = obj_min_x_scaled + paste_pos_for_kept_patch[0]
            final_min_y = obj_min_y_scaled + paste_pos_for_kept_patch[1]
            final_max_x = obj_max_x_scaled + paste_pos_for_kept_patch[0]
            final_max_y = obj_max_y_scaled + paste_pos_for_kept_patch[1]

            # 确保坐标在 Mosaic 图像边界内且有效
            final_min_x_clamped = max(0, min(final_min_x, mosaic_w - 1))
            final_min_y_clamped = max(0, min(final_min_y, mosaic_h - 1))
            final_max_x_clamped = max(0, min(final_max_x, mosaic_w - 1))
            final_max_y_clamped = max(0, min(final_max_y, mosaic_h - 1))

            if final_max_x_clamped > final_min_x_clamped and final_max_y_clamped > final_min_y_clamped:
                new_shape = shape.copy()
                new_shape['points'] = [
                    [final_min_x_clamped, final_min_y_clamped],
                    [final_max_x_clamped, final_min_y_clamped],
                    [final_max_x_clamped, final_max_y_clamped],
                    [final_min_x_clamped, final_max_y_clamped]
                ]
                new_total_annotations['shapes'].append(new_shape)

    # 4. 3的其余区域，去其余三张图像中，裁剪对应区域的大小，放入3中其余区域
    # 移除已用于主图像块的 mosaic 象限索引
    remaining_shuffled_mosaic_indices = [idx for i, idx in enumerate(shuffled_mosaic_quadrant_indices) if i != target_mosaic_quadrant_for_main_idx_in_shuffled]
    
    # 确保我们有足够其他图像来填充
    num_other_images_needed = len(remaining_shuffled_mosaic_indices)
    if len(other_imgs_anns_list) < num_other_images_needed:
        print(f"警告：需要 {num_other_images_needed} 张其他图像，但只有 {len(other_imgs_anns_list)} 张可用。Mosaic 可能不完整。")
        # 可以选择用灰色填充，或者重复使用图像
        # 这里我们简单地跳过无法填充的区域

    for i in range(min(num_other_images_needed, len(other_imgs_anns_list))):
        other_img_tuple = other_imgs_anns_list[i]
        other_img, other_ann = other_img_tuple
        other_w, other_h = other_img.size

        # 获取当前要填充的 mosaic 象限的定义
        current_mosaic_quad_original_idx = remaining_shuffled_mosaic_indices[i]
        mosaic_quad_to_fill_def = mosaic_quadrants_definitions[current_mosaic_quad_original_idx]
        
        paste_pos_other = mosaic_quad_to_fill_def['pos']
        target_fill_w = mosaic_quad_to_fill_def['coords'][2] - mosaic_quad_to_fill_def['coords'][0]
        target_fill_h = mosaic_quad_to_fill_def['coords'][3] - mosaic_quad_to_fill_def['coords'][1]

        # 从其他图像中裁剪一个与 target_fill_w x target_fill_h 大小相同的区域
        # 如果其他图像小于目标尺寸，先将其放大（保持宽高比）到至少能覆盖目标尺寸
        # 然后从中随机裁剪
        img_to_crop_from = other_img
        current_other_w, current_other_h = other_w, other_h
        scale_x_other_patch = 1.0
        scale_y_other_patch = 1.0

        if current_other_w < target_fill_w or current_other_h < target_fill_h:
            scale_w_needed = target_fill_w / current_other_w if current_other_w > 0 else float('inf')
            scale_h_needed = target_fill_h / current_other_h if current_other_h > 0 else float('inf')
            overall_scale = max(scale_w_needed, scale_h_needed)
            
            scaled_other_w = int(current_other_w * overall_scale)
            scaled_other_h = int(current_other_h * overall_scale)
            img_to_crop_from = other_img.resize((scaled_other_w, scaled_other_h), Image.LANCZOS)
            
            current_other_w, current_other_h = scaled_other_w, scaled_other_h
            # 这个缩放是针对整个 other_img 的，用于后续裁剪和标注调整
            scale_x_other_patch = overall_scale 
            scale_y_other_patch = overall_scale
        
        # 现在 current_other_w >= target_fill_w and current_other_h >= target_fill_h (或近似)
        # 尝试多次找到不切割标签的裁剪区域
        best_crop_coords = None
        found_non_cutting_crop = False
        max_attempts = 100  # 最大尝试次数

        for attempt_idx in range(max_attempts):
            # 随机选择裁剪起点
            rand_range_x = max(0, current_other_w - target_fill_w)
            rand_range_y = max(0, current_other_h - target_fill_h)

            temp_crop_x1 = random.randint(0, rand_range_x) if rand_range_x >= 0 else 0 # rand_range_x is always >=0
            temp_crop_y1 = random.randint(0, rand_range_y) if rand_range_y >= 0 else 0 # rand_range_y is always >=0
            temp_crop_x2 = temp_crop_x1 + target_fill_w
            temp_crop_y2 = temp_crop_y1 + target_fill_h
            
            # Ensure crop coordinates are within the bounds of img_to_crop_from
            temp_crop_x2 = min(temp_crop_x2, current_other_w)
            temp_crop_y2 = min(temp_crop_y2, current_other_h)

            if not _is_label_cut_by_crop(other_ann.get('shapes', []),
                                         temp_crop_x1, temp_crop_y1, temp_crop_x2, temp_crop_y2,
                                         scale_x_other_patch, scale_y_other_patch):
                best_crop_coords = (temp_crop_x1, temp_crop_y1, temp_crop_x2, temp_crop_y2)
                found_non_cutting_crop = True
                break # Found a good crop
            
        #     if attempt_idx == 0: # Store the first attempt if all attempts might cut labels
        #         best_crop_coords = (temp_crop_x1, temp_crop_y1, temp_crop_x2, temp_crop_y2)
        
        # if not found_non_cutting_crop:
        #     # print(f"Warning: Could not find a non-cutting crop for image {other_ann.get('imagePath', 'unknown')} after {max_attempts} attempts. Using potentially cutting crop.")
        #     if best_crop_coords is None: # Fallback if target_fill_w/h was 0 or other edge cases
        #         rand_range_x = max(0, current_other_w - target_fill_w)
        #         rand_range_y = max(0, current_other_h - target_fill_h)
        #         default_crop_x1 = random.randint(0, rand_range_x) if rand_range_x >=0 else 0
        #         default_crop_y1 = random.randint(0, rand_range_y) if rand_range_y >=0 else 0
        #         best_crop_coords = (
        #             default_crop_x1,
        #             default_crop_y1,
        #             min(default_crop_x1 + target_fill_w, current_other_w),
        #             min(default_crop_y1 + target_fill_h, current_other_h)
        #         )

        crop_x1, crop_y1, crop_x2, crop_y2 = best_crop_coords
        
        if crop_x2 > crop_x1 and crop_y2 > crop_y1: # Ensure the crop dimensions are valid
            cropped_patch_other = img_to_crop_from.crop((crop_x1, crop_y1, crop_x2, crop_y2))
            output_img.paste(cropped_patch_other, paste_pos_other)
        # else:
            # print(f"Warning: Skipping paste for an invalid crop area for image {other_ann.get('imagePath', 'unknown')}. Crop: {(crop_x1, crop_y1, crop_x2, crop_y2)}")

        # 处理从其他图像裁剪的区域的标注
        for shape in other_ann.get('shapes', []):
            original_points_other = shape['points'] # 这些点是相对于原始 other_img 的
            if not original_points_other or not all(isinstance(p, list) and len(p) == 2 for p in original_points_other):
                continue

            # 首先，将原始标注点根据 other_img 的缩放 (scale_x_other_patch, scale_y_other_patch) 进行调整
            scaled_points_other = []
            for p_x, p_y in original_points_other:
                scaled_points_other.append([p_x * scale_x_other_patch, p_y * scale_y_other_patch])
            
            xs_scaled = [p[0] for p in scaled_points_other]
            ys_scaled = [p[1] for p in scaled_points_other]
            obj_min_x_scaled, obj_min_y_scaled, obj_max_x_scaled, obj_max_y_scaled = min(xs_scaled), min(ys_scaled), max(xs_scaled), max(ys_scaled)

            # 检查缩放后的标注是否与裁剪区域 (crop_x1, crop_y1, crop_x2, crop_y2) 有交集
            # 这些坐标是相对于 img_to_crop_from (可能已缩放的 other_img)
            inter_crop_x1 = max(obj_min_x_scaled, crop_x1)
            inter_crop_y1 = max(obj_min_y_scaled, crop_y1)
            inter_crop_x2 = min(obj_max_x_scaled, crop_x2)
            inter_crop_y2 = min(obj_max_y_scaled, crop_y2)

            if inter_crop_x2 > inter_crop_x1 and inter_crop_y2 > inter_crop_y1:
                # 转换到裁剪块 (cropped_patch_other) 的局部坐标
                obj_min_x_patch_local = inter_crop_x1 - crop_x1
                obj_min_y_patch_local = inter_crop_y1 - crop_y1
                obj_max_x_patch_local = inter_crop_x2 - crop_x1
                obj_max_y_patch_local = inter_crop_y2 - crop_y1

                # 转换到 Mosaic 图像的全局坐标
                final_min_x = obj_min_x_patch_local + paste_pos_other[0]
                final_min_y = obj_min_y_patch_local + paste_pos_other[1]
                final_max_x = obj_max_x_patch_local + paste_pos_other[0]
                final_max_y = obj_max_y_patch_local + paste_pos_other[1]

                # 确保坐标在 Mosaic 图像边界内且有效
                final_min_x_clamped = max(0, min(final_min_x, mosaic_w - 1))
                final_min_y_clamped = max(0, min(final_min_y, mosaic_h - 1))
                final_max_x_clamped = max(0, min(final_max_x, mosaic_w - 1))
                final_max_y_clamped = max(0, min(final_max_y, mosaic_h - 1))

                if final_max_x_clamped > final_min_x_clamped and final_max_y_clamped > final_min_y_clamped:
                    new_shape = shape.copy()
                    new_shape['points'] = [
                        [final_min_x_clamped, final_min_y_clamped],
                        [final_max_x_clamped, final_min_y_clamped],
                        [final_max_x_clamped, final_max_y_clamped],
                        [final_min_x_clamped, final_max_y_clamped]
                    ]
                    new_total_annotations['shapes'].append(new_shape)
    
    # 更新最终标注中的图像尺寸
    new_total_annotations['imageHeight'] = mosaic_h
    new_total_annotations['imageWidth'] = mosaic_w

    return output_img, new_total_annotations

# --- Main Processing Function --- #

def process_images(input_dir, annotation_input_dir, output_dir, num_augmentations_per_image):
    """Processes all images in the input directory, applying random augmentations."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    else: # Clear output directory if it exists to avoid mixing old and new data
        print(f"Clearing existing output directory: {output_dir}")
        shutil.rmtree(output_dir)
        os.makedirs(output_dir)

    output_image_dir = os.path.join(output_dir, 'images')
    output_annotation_dir = os.path.join(output_dir, 'images') # Store annotations separately
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_annotation_dir, exist_ok=True)

    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        print(f"No images found in {input_dir}")
        return

    augmentation_functions = [
        ('rotate', augment_rotate),
        ('translate', augment_translate),
        ('brightness', augment_brightness),
        ('gaussian_blur', augment_gaussian_blur)
        # Mosaic is handled separately due to requiring multiple images
    ]

    total_images_processed = 0
    for i, image_filename in enumerate(image_files):
        image_path = os.path.join(input_dir, image_filename)
        print(f"\nProcessing image {i+1}/{len(image_files)}: {image_filename}")

        base_img, base_annotations = get_image_and_annotations(image_path, annotation_input_dir)
        if base_img is None or base_annotations is None:
            continue

        for aug_count in range(num_augmentations_per_image):
            augmented_img, augmented_annotations = base_img.copy(), json.loads(json.dumps(base_annotations)) # Deep copy
            applied_augmentations_names = [] # Renamed for clarity, used for logging

            # Apply a random number of non-mosaic augmentations (e.g., 1 to 3)
            num_simple_augs = random.randint(1, min(2, len(augmentation_functions)))
            selected_augs = random.sample(augmentation_functions, num_simple_augs)

            for aug_name, aug_func in selected_augs:
                if not augmented_img or not augmented_annotations.get('shapes'): # Skip if no valid shapes left
                    break
                augmented_img, augmented_annotations = aug_func(augmented_img, augmented_annotations)
                applied_augmentations_names.append(aug_name)
                # The imagePath in annotations is now set just before saving, using the final output filename.

            if augmented_img and augmented_annotations.get('shapes'): # Save if still valid
                original_base_for_saving, original_ext_for_saving = os.path.splitext(image_filename)

                final_image_filename_stem = f"{original_base_for_saving}_{aug_count}"
                final_image_filename = f"{final_image_filename_stem}{original_ext_for_saving}"
                final_annotation_filename = f"{final_image_filename_stem}.json"

                output_img_path = os.path.join(output_image_dir, final_image_filename)
                output_ann_path = os.path.join(output_annotation_dir, final_annotation_filename)

                augmented_annotations['imagePath'] = final_image_filename # Set final imagePath

                save_augmented_data(output_img_path, output_ann_path, augmented_img, augmented_annotations)
                total_images_processed +=1
                print(f"  Saved augmented: {final_image_filename} (augs: {', '.join(applied_augmentations_names)})")

        #num_mosaic = int(num_augmentations_per_image * 0.5)
        num_mosaic = 0
        # Mosaic Augmentation (applied separately, once per original image if enough images are available)
        for cur in range(num_mosaic):
            if len(image_files) >= 4: #and random.random() < 0.5: # Apply mosaic with 50% chance if enough images
                #print(f"Attempting Mosaic for {image_filename}...")
                # Select 3 other random images for mosaic
                other_image_files = [f for f in image_files if f != image_filename]
                if len(other_image_files) < 3:
                    print("Not enough other images for mosaic, skipping.")
                    continue

                selected_for_mosaic_files = random.sample(other_image_files, 3)
                images_for_mosaic_data = [(base_img, json.loads(json.dumps(base_annotations)))] # Start with the current image

                valid_mosaic_inputs = True
                for mosaic_img_file in selected_for_mosaic_files:
                    mosaic_img_path = os.path.join(input_dir, mosaic_img_file)
                    img_data, ann_data = get_image_and_annotations(mosaic_img_path, annotation_input_dir)
                    if img_data and ann_data:
                        images_for_mosaic_data.append((img_data, ann_data))
                    else:
                        valid_mosaic_inputs = False
                        break
                
                if valid_mosaic_inputs and len(images_for_mosaic_data) == 4:
                    # Use the dimensions of the first image in the mosaic list as the output size
                    first_image_for_mosaic, first_ann_for_mosaic = images_for_mosaic_data[0]
                    mosaic_output_size_w = first_image_for_mosaic.width
                    mosaic_output_size_h = first_image_for_mosaic.height

                    # If annotations provide imageWidth and imageHeight, prefer those from the first image's annotation for consistency
                    # This handles cases where the image object might have been resized before this point but annotations hold original dims
                    mosaic_output_size_w = first_ann_for_mosaic.get('imageWidth', mosaic_output_size_w)
                    mosaic_output_size_h = first_ann_for_mosaic.get('imageHeight', mosaic_output_size_h)

                    mosaic_img, mosaic_annotations = augment_mosaic(images_for_mosaic_data, output_size=(mosaic_output_size_w, mosaic_output_size_h))
                    if mosaic_img and mosaic_annotations: # Check if mosaic_img and annotations dict exist
                        original_base_for_mosaic, original_ext_for_mosaic = os.path.splitext(image_filename)
                        
                        # Use num_augmentations_per_image as the index for mosaic augmentation
                        mosaic_aug_index = num_augmentations_per_image + cur
                        
                        final_mosaic_filename_stem = f"{original_base_for_mosaic}_{mosaic_aug_index}"
                        final_mosaic_image_filename = f"{final_mosaic_filename_stem}{original_ext_for_mosaic}"
                        final_mosaic_annotation_filename = f"{final_mosaic_filename_stem}.json"
                        
                        mosaic_annotations['imagePath'] = final_mosaic_image_filename # Update imagePath
                        
                        output_img_path = os.path.join(output_image_dir, final_mosaic_image_filename)
                        output_ann_path = os.path.join(output_annotation_dir, final_mosaic_annotation_filename)
                        
                        save_augmented_data(output_img_path, output_ann_path, mosaic_img, mosaic_annotations)
                        total_images_processed +=1
                        
                        if mosaic_annotations.get('shapes') and len(mosaic_annotations['shapes']) > 0:
                            print(f"  Saved mosaic: {final_mosaic_image_filename}  (augs: brightness, rotate, gaussian_blur)")
                        else:
                            print(f"  Saved mosaic: {final_mosaic_image_filename} (no annotations)")
                    else: # This case means augment_mosaic itself failed to return an image or annotation dict
                        print(f"Mosaic augmentation failed (no image or annotation structure returned) for {image_filename}")
                else:
                    print(f"Could not gather 4 valid images/annotations for mosaic with {image_filename}")

    print(f"\n--- Augmentation Complete ---")
    print(f"Total images processed and saved: {total_images_processed}")
    print(f"Augmented images saved in: {output_image_dir}")
    print(f"Augmented annotations saved in: {output_annotation_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Apply data augmentations to images and their JSON annotations for YOLO dataset generation.')
    parser.add_argument('--i', type=str, required=True, help='Directory containing the original images.')
    parser.add_argument('--json_input_dir', type=str or None, required=False, help='Directory containing the original JSON annotation files (must correspond to images in input_dir).')
    parser.add_argument('--out', type=str, required=True, help='Directory to save augmented images and annotations.')
    parser.add_argument('--n', type=int, default=1, help='Number of augmented versions to create per original image (for non-mosaic augmentations).')

    args = parser.parse_args()

    # Example usage (for testing, replace with actual paths):
    # args.input_dir = 'D:/Database/Project/YOLO/AutoDailyTKFM/datasets/val/images_test_input'
    # args.annotation_input_dir = 'D:/Database/Project/YOLO/AutoDailyTKFM/datasets/val/images_test_input' # Assuming annotations are with images
    # args.output_dir = 'D:/Database/Project/YOLO/AutoDailyTKFM/datasets/val/augmented_output'
    # args.num_augmentations = 2

    
    #args.input_dir = "datasets/val/images"
    args.json_input_dir = args.i
    #args.out = args = "datasets/train/images"
    if not os.path.isdir(args.i):
        print(f"Error: Input image directory not found: {args.i}")
        exit(1)
    if not os.path.isdir(args.json_input_dir):
        print(f"Error: Input annotation directory not found: {args.json_input_dir}")
        exit(1)

    process_images(args.i, args.json_input_dir, args.out, args.n)