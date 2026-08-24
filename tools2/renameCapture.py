import os
import json
from PIL import Image
from PIL.ExifTags import TAGS
from datetime import datetime

def get_creation_time(image_path):
    """
    获取图片的创建时间。如果无法从EXIF数据中获取，则返回文件的修改时间。
    """
    try:
        with Image.open(image_path) as img:
            exif_data = img._getexif()
            if exif_data:
                for tag_id, value in exif_data.items():
                    tag = TAGS.get(tag_id, tag_id)
                    if tag == "DateTimeOriginal":
                        return datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass

    # 如果没有EXIF数据，使用文件的修改时间
    return datetime.fromtimestamp(os.path.getmtime(image_path))

def sort_and_rename_images(directory):
    """
    按照创建时间和文件名排序，并将图片重命名为4位数字格式。
    """
    # 获取目录下所有jpg、jpeg和png文件
    files = [f for f in os.listdir(directory) if f.lower().endswith('.jpg') or f.lower().endswith('.jpeg') or f.lower().endswith('.png')]
    if not files:
        print("目录中没有找到任何JPG或JPEG或PNG文件。")
        return

    # 构建文件信息列表，包含文件路径、创建时间和文件名
    file_info = []
    for file in files:
        file_path = os.path.join(directory, file)
        creation_time = get_creation_time(file_path)
        file_info.append((file_path, creation_time, file))

    # 按创建时间排序，如果时间相同则按文件名排序
    file_info.sort(key=lambda x: (x[2],x[1]))

    # 重命名文件
    for index, (file_path, _, _) in enumerate(file_info, start=1):
        # 根据文件扩展名决定新的文件名
        if file_path.lower().endswith('.jpg'):
            new_name = f"{index:04d}.jpg"
        elif file_path.lower().endswith('.png'):
            new_name = f"{index:04d}.png"
        elif file_path.lower().endswith('.jpeg'):
            new_name = f"{index:04d}.jpeg"
        elif file_path.lower().startswith('0'):
            print(file_path)
            continue  # 忽略以0开头的文件
        else:
            print(f"未知的文件类型: {file_path}, 跳过重命名。")
            continue  # 忽略其他文件类型

        new_path = os.path.join(directory, new_name)

        # 避免覆盖已有文件
        if os.path.exists(new_path):
            print(f"目标文件 {new_name} 已存在，跳过重命名。")
            continue

        os.rename(file_path, new_path)
        print(f"已重命名: {os.path.basename(file_path)} -> {new_name}")

#因重命名图像导致新图像名称和json名称不匹配
def sort_and_rename_json(directory,new_dir):
    """
    按照创建时间和文件名排序，并将JSON文件重命名为4位数字格式。
    """
    # 获取目录下所有json文件
    files = [f for f in os.listdir(directory) if f.lower().endswith('.json')]
    if not files:
        print("目录中没有找到任何JSON文件。")
        return

    # 构建文件信息列表，包含文件路径、创建时间和文件名
    file_info = []
    for file in files:
        file_path = os.path.join(directory, file)
        creation_time = get_creation_time(file_path)
        file_info.append((file_path, creation_time, file))

    # 按创建时间排序，如果时间相同则按文件名排序
    file_info.sort(key=lambda x: (x[2],x[1]))

    # 重命名文件
    for index, (file_path, _, file) in enumerate(file_info, start=1):
        # 根据文件扩展名决定新的文件名
        if file_path.lower().endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                source_idx = json.load(f)['imagePath'].split('.')[0]
                new_name = f"{source_idx}.json"
        # elif file_path.lower().startswith('0'):
        #     print(file_path)
        #     continue  # 忽略以0开头的文件
        else:
            print(f"未知的文件类型: {file_path}, 跳过重命名。")
            continue  # 忽略其他文件类型

        new_path = os.path.join(new_dir, new_name)

        # 避免覆盖已有文件
        if os.path.exists(new_path):
            print(f"目标文件 {new_name} 已存在，跳过重命名。")
            continue

        os.rename(file_path, new_path)
        print(f"已重命名: {os.path.basename(file_path)} -> {new_name}")



if __name__ == "__main__":
    # 指定目标目录
    target_directory = f'D:\\Project\\YOLO\\Datasets\\TKFM\\datasets\\val\\text'
    new_directory = f'D:\\Project\\YOLO\\Datasets\\TKFM\\datasets\\val\\text_renamed'

    if not os.path.exists(new_directory):
        os.makedirs(new_directory)

    if os.path.isdir(target_directory):
        sort_and_rename_json(target_directory, new_directory)
    else:
        print("无效的目录路径，请重新运行并输入正确的路径。")