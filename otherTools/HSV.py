import cv2
import numpy as np

def nothing(x):
    pass

# 创建一个黑色背景的窗口
img = np.zeros((500, 1024, 3), np.uint8)
cv2.namedWindow('HSV Color Picker')

# 创建滑动条
cv2.createTrackbar('H', 'HSV Color Picker', 0, 179, nothing)  # H: 0-179
cv2.createTrackbar('S', 'HSV Color Picker', 0, 255, nothing)  # S: 0-255
cv2.createTrackbar('V', 'HSV Color Picker', 0, 255, nothing)  # V: 0-255

while True:
    # 获取当前滑动条的值
    h = cv2.getTrackbarPos('H', 'HSV Color Picker')
    s = cv2.getTrackbarPos('S', 'HSV Color Picker')
    v = cv2.getTrackbarPos('V', 'HSV Color Picker')

    # 创建 HSV 图像
    hsv_color = np.uint8([[[h, s, v]]])
    
    # 将 HSV 转换为 BGR
    bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)
    
    # 设置图像颜色
    img[:] = bgr_color

    # 显示图像
    cv2.imshow('HSV Color Picker', img)

    # 按下 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()