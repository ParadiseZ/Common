import os
import re
import cv2
import subprocess
import numpy as np

def get_next_filename(directory):
    max_num = 0
    for filename in os.listdir(directory):
        match = re.match(r'^(\d{4})\.jpg$', filename)
        if match:
            num = int(match.group(1))
            if num > max_num:
                max_num = num
                #print(max_num, match.group(1))

    next_num = max_num + 1
    
    return f'{next_num:04d}.jpg'
def adb_screencap_and_resize(devices,screenshot_path, filename):
    # 执行 ADB 命令并捕获输出
    if(devices is None):
        result = subprocess.run(
            ['adb', 'exec-out', 'screencap', '-p'],
            stdout=subprocess.PIPE,
            check=True
        )
    else:
        result = subprocess.run(
            #['adb', 'exec-out', 'screencap', '-p'],
            ['adb','-s',devices, 'exec-out', 'screencap', '-p'],
            stdout=subprocess.PIPE,
            check=True
        )
    
    # 由于 Windows 和 Linux 的 screencap 输出格式略有不同，需要处理 \r\n 问题
    #screenshot_data = result.stdout.replace(b'\r\n', b'\n') if os.name == 'nt' else result.stdout
    screenshot_data =  result.stdout
    # 将二进制数据转换为 NumPy 数组
    nparr = np.frombuffer(screenshot_data, np.uint8)
    
    # 使用 OpenCV 解码图像数据
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Failed to decode the image from ADB screencap.")
    
    # 如果提供了新的尺寸，则调整图像大小
    
    width = img.shape[1]
    height = img.shape[0]
    if width > height:
        if width<=1920:
            width = 1280
        else:
            width = int(width/(height/720))
        height = 720
    else:
        if height <= 1920:
            height = 1280
        else:
            height = int(height/(width/720))
        width = 720
    img = cv2.resize(img,( width, height))
    # 构建完整的文件路径
    full_path = os.path.join(screenshot_path, filename)
    print(f'Taking screenshot as {full_path}!')
    # 保存处理后的图像到本地
    cv2.imwrite(full_path, img)

def main():
    devices = '127.0.0.1:16416'
    devices = '127.0.0.1:5555'
    devices = '192.168.123.7:41179'
    devices = None
    screenshot_path = f'D:/Database/Project/YOLO/images/TKFM_test'
    filename = get_next_filename(screenshot_path)

    # 使用adb命令截图
    #os.system(f'adb exec-out screencap -p > "{os.path.join(screenshot_path, filename)}"')
    adb_screencap_and_resize(devices,screenshot_path, filename)

if __name__ == '__main__':
    main()