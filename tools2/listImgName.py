import os

# 设置要搜索的目录和输出文件
#search_dir = f'../datasets/val/images'
#search_dir = f'D:/Database/Project/YOLO/AutoDailyTKFM/datasets/val/images'
search_dir = f'D:/Database/Project/YOLO/AutoDailyTKFM/all_images'
# search_dir = f'D:/Database/Project/ch_PP-OCRv4_rec_infer/chkoen_5w/images'
# search_dir = f'D:/Database/Project/ch_PP-OCRv4_rec_infer/IIIT5K/test'
# search_dir = f'D:/Database/Project/PaddleOCR-release-2.10/train_data'
#search_dir = f'D:/Database/Project/TextRecognitionDataGenerator/out'

output_file = 'valImageNamelist.txt'
output_file = 'imageNamelist.txt'
#output_file = 'imageNamelistEN.txt'

# 打开输出文件用于写入
with open(output_file, 'w', encoding='utf-8') as f:
    # 递归遍历目录
    for root, dirs, files in os.walk(search_dir):
        for file in files:
            if file.endswith('.jpg') or file.endswith('.png'):
                # 构造完整路径
                full_path = os.path.join(root, file)
                full_path = full_path.replace("\\", "/")  # 替换反斜杠为正斜杠（可选）
                # 写入文件
                #print(full_path)
                f.write(full_path+"\n")  # 统一使用正斜杠路径（可选）

print(f"文件列表已生成：{output_file}")