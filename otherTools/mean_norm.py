import cv2
import numpy as np
import glob
# 初始化变量
mean, stdev = np.zeros(3), np.zeros(3)
image_paths = "D:/Database/Project/YOLO/AutoDailyTKFM/datasets/images/train"

for image_path in glob.glob(image_paths+"/*.png"):
    # 读取图像
    img = cv2.imread(image_path)
    # 转换为浮点数以便计算
    img = img.astype(np.float32) / 255.0
    # 更新均值和方差
    mean += img.mean(axis=(0, 1))
    stdev += img.std(axis=(0, 1))

# 计算平均均值和方差
mean /= len(image_paths)
stdev /= len(image_paths)

print("Mean:", mean)
print("Standard Deviation:", stdev)