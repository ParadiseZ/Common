import cv2
import numpy as np

# 定义颜色类别和对应的名称
COLOR_NAMES = {
    0: "Black",
    1: "Gray",
    2: "White",
    3: "Red",
    4: "Orange",
    5: "Yellow",
    6: "Green",
    7: "Cyan",
    8: "Blue",
    9: "Purple"
}

# 定义 h_category 数组
h_category = [
    # 0-10: 3 (Red)11
    3, 3, 3, 3, 3, 
    3, 3, 3, 3, 3, 3,
    # 11-25: 4 (Orange)15
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    # 26-34: 5 (Yellow)9
    5, 5, 5, 5, 5, 5, 5, 5, 5,
    # 35-77: 6 (Green)43
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    # 78-99: 7 (Cyan)22
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    # 100-124: 8 (Blue)25
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    # 125-155: 9 (Purple)31
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    # 156-180: 3 (Red)25
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3
]

def rgb_to_color_mapping(r, g, b):
    # 将 RGB 转换为 OpenCV 的 HSV 格式
    pixel = np.uint8([[[r, g, b]]])
    hsv = cv2.cvtColor(pixel, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[0][0]
    
    # 归一化 H 值到 0-180 范围
    h = int(h)
    s = int(s)
    v = int(v)
    #print(f"RGB({r}, {g}, {b})-→: HSV({h}, {s}, {v})")
    # 实现 colorMapping 逻辑
    category = colorTrans(h, s, v)

    return category, h ,s, v

def colorTrans(h, s, v):
    # 获取颜色名称
    if v <= 46:
        category = 0  # Black
    elif s <= 43 and v <= 220:
        category = 1  # Gray
    elif s <= 30:
        category = 2  # White
    else:
        #category = h_category[h] if 0 <= h < len(h_category) else 0  # 默认黑色
        a = (int)(3 + (h / 10))
        b2 =  (int)((s - 30)/75)
        c =  (int) ((v - 46)/70)
        b2 = (a+b2)*(a+b2+1)/2 + b2;
        category = (b2+c)*(b2+c+1)/2 + c;
    return category

# 测试方法
if __name__ == "__main__":
    # 输入 RGB 值
    r, g, b = 166,98,0 # 示例：红色
    category, h, s, v = rgb_to_color_mapping(r, g, b)
    print(f"RGB({r}, {g}, {b})-→:HSV({h}, {s}, {v})-→: {category}")
    r, g, b = 252,139,0 # 示例：红色
    category, h, s, v = rgb_to_color_mapping(r, g, b)
    print(f"RGB({r}, {g}, {b})-→:HSV({h}, {s}, {v})-→: {category}")
    h, s, v = 116,209,78
    category = colorTrans(h, s, v)
    print(f"HSV({h}, {s}, {v})-→: {category}")