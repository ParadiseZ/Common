import os
from PIL import Image

def check_image_format_pillow(file_path):
    """返回 (是否匹配, 实际格式, 预期格式)"""
    # 1. 获取预期格式（去掉点并转大写）
    ext = os.path.splitext(file_path)[1][1:].upper()
    # 处理 .jpg 和 .jpeg 的统一问题
    if ext == 'JPG':
        ext = 'JPEG'
    
    try:
        with Image.open(file_path) as img:
            # 2. 获取实际格式（Pillow 内部读取了文件头）
            actual = img.format  # 返回 'JPEG', 'PNG', 'GIF' 等
        
        # 3. 比较（注意 PNG 等格式大小写一致）
        is_match = (actual == ext)
        return is_match, actual, ext
    except Exception as e:
        # 文件损坏或非图片格式
        return False, f"读取失败({e})", ext
def check_img_file_isformat(directory):
    files = [f for f in os.listdir(directory) if f.lower().endswith('.jpg') or f.lower().endswith('.jpeg') or f.lower().endswith('.png')]
    if not files:
        print("目录中没有找到任何JPG或JPEG或PNG文件。")
        return False, "目录中没有找到任何JPG或JPEG或PNG文件。", []

    for file in files:
        file_path = os.path.join(directory, file)
        is_match, actual, ext = check_image_format_pillow(file_path)
        if not is_match:
            print(f"{is_match}, 实际: {actual}, 预期: {ext}, 文件: {file_path}")
            convert_to_rgb(file_path)
            

def check_not_rgb(png_path):
    with Image.open(png_path) as img:
        if img.mode != 'RGB':
            print(f"文件 {png_path} 不是 RGB 模式，而是 {img.mode} 模式。")
    
def convert_to_rgb(png_path):
    with Image.open(png_path) as img:
        print(f"正在处理文件 {png_path}，当前模式: {img.mode}")
        if img.mode == 'RGBA':
            # 创建一个白色背景（RGB），大小与原图一致
            background = Image.new('RGB', img.size, (255, 255, 255))
            # 将 PNG 粘贴到背景上，使用 alpha 通道作为蒙版
            background.paste(img, (0, 0), img)   # 第三个参数是蒙版，用 img 自身的 alpha
            img = background
            img.save(png_path, 'JPEG', quality=85)
            print(f"已将 {png_path} 从 RGBA 转换为 RGB 并保存。")
        elif img.mode != 'RGB':
            img = img.convert('RGB')
            img.save(png_path, 'JPEG', quality=85)
            print(f"已将 {png_path} 从 {img.mode} 转换为 RGB 并保存。")
        
if __name__ == "__main__":
    # 指定目标目录
    target_directory = f'D:\\Project\\YOLO\\Datasets\\TKFM\\datasets\\val'
    check_img_file_isformat(target_directory)

    # relative_path = os.path.join(target_directory, '0165.jpg')
    # with Image.open(relative_path) as img:
    #     img = img.convert('RGB')
    #     img.save(relative_path, 'JPEG', quality=85)
    #     print(f"已将 {relative_path} 从 {img.mode} 转换为 RGB 并保存。")
        
