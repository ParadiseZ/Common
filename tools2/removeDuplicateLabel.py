import json
import os
from collections import defaultdict

def remove_duplicate_labels(folder, save_inplace=True):
    for filename in os.listdir(folder):
        if not filename.endswith('.json'):
            continue
        path = os.path.join(folder, filename)
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        shapes = data.get('shapes', [])
        seen = set()
        unique_shapes = []
        removed = 0
        
        for shape in shapes:
            pts = tuple(tuple(p) for p in shape['points'])
            if pts not in seen:
                seen.add(pts)
                unique_shapes.append(shape)
            else:
                removed += 1
        
        if removed > 0:
            data['shapes'] = unique_shapes
            out_path = path if save_inplace else path.replace('.json', '_cleaned.json')
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"{filename}: 移除了 {removed} 个重复标签")

# 使用
folder = r"./datasets/val/images"  # 改成你的路径
remove_duplicate_labels(folder)