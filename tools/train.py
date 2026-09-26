from ultralytics import YOLO

# Load a model
#model = YOLO("yolov5n.yaml").load("yolov5nu.pt")  # build from YAML and transfer weights

#model = YOLO("yolo26n.pt") # txt
model = YOLO("yolo26s.pt") # img

# Train the model
#results = model.train(data="coco8.yaml", epochs=10, imgsz=640, resume=False ,device="cpu",batch = 16, amp = False,optimizer='AdamW')

yaml_path = "./datasets/coco8_img.yaml"

if __name__ == "__main__":
    #model.info()
    #imgsz * multi_scale
    results = model.train(data=yaml_path, epochs=100, imgsz=800, resume=False ,device=0,batch = 0.7, 
                          amp = True,half = True, patience=10, rect = False, multi_scale=0.16,
                          fliplr=0.0         # 水平翻转关闭
                          ## 使用本地增强数据集，故关闭以下内容
                            # ,mosaic=0.0,         # 马赛克关闭
                            # mixup=0.0,          # 混合增强关闭
                            # hsv_h=0.015,        # gu色调轻度扰动
                            # hsv_s=0.3,          # 饱和度扰动
                            # hsv_v=0.3,          # 亮度扰动
                            
                            # flipud=0.0,         # 倒立翻转关闭
                            # scale=0.2,         # 缩放扰动
                            # translate=0.2,      # 平移扰动
                            # close_mosaic=10,    # 最后10轮关闭马赛克，在真实未拼接形态上稳定收敛
                            )
    #results = model.train(data=yaml_path, epochs=100, imgsz=672, resume=False ,device='0' ,batch = 8, amp = False,half = True)