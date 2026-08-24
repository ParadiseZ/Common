import cv2
import matplotlib.pyplot as plt
import numpy as np
import glob
import os

def plot_bounding_boxes(image_path, label_path):
    # 读取图像
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV 使用 BGR 格式，转换为 RGB
    
    # 读取标签文件
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    # 将标签文件中的信息转换为边界框坐标
    height, width, _ = image.shape
    for line in lines:
        class_id, x_center, y_center, bbox_width, bbox_height = map(float, line.split())
        x_center, y_center, bbox_width, bbox_height = int(x_center * width), int(y_center * height), int(bbox_width * width), int(bbox_height * height)
        
        # 计算边界框的左上角和右下角坐标
        x1, y1 = int(x_center - bbox_width / 2), int(y_center - bbox_height / 2)
        x2, y2 = int(x_center + bbox_width / 2), int(y_center + bbox_height / 2)
        
        # 绘制边界框
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 添加类别标签
        cv2.putText(image, str(int(class_id)), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 显示图像
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    plt.axis('off')
    plt.show()

# 示例：检查一张图像及其对应的标签
image_path = 'D:/Database/Project/ultralytics/datasets/images/val'
label_path = 'D:/Database/Project/ultralytics/datasets/labels/val'

for imgPath in glob.glob(image_path+'/*.png'):
    fileName = os.path.basename(imgPath)
    file = fileName[:fileName.index('.')]
    labelPath = os.path.join(label_path,file+'.txt')
    plot_bounding_boxes(imgPath, labelPath)