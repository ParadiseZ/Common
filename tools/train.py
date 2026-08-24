from ultralytics import YOLO

# Load a model
#model = YOLO("yolov8n.yaml")  # build a new model from YAML
#model = YOLO("yolov5n.yaml").load("yolov5nu.pt")  # build from YAML and transfer weights
#model = YOLO("yolo11.yaml") # load a pretrained model (recommended for training)

#model = YOLO("yolo26n.pt") # txt
model = YOLO("yolo26s.pt") # img

# Train the model
#results = model.train(data="coco8.yaml", epochs=10, imgsz=640, resume=False ,device="cpu",batch = 16, amp = False,optimizer='AdamW')

yaml_path = "./datasets/coco8_img.yaml"

#model = YOLO("D:/Database/Project/YOLO/AutoDailyTKFM/model/241107v11/last.pt")
#model = YOLO("D:/Database/Project/YOLO/AutoDailyTKFM/model/yolov8s.pt")
#model = YOLO("D:/Database/Project/YOLO/AutoDailyTKFM/runs/detect/train/weights/last.pt")
#model = YOLO("D:/Database/Project/YOLO/train_res_model/241114_60_v11/best.pt")


# # 冻结模型的底层特征提取器【继续训练】
# model.freeze()

# # 或者指定冻结哪些层
# #model.freeze(['backbone'])

# # 如果需要解冻某些层（例如只训练高层部分）
# #model.unfreeze(['head'])
#coco
#results = model.train(data=yaml_path, epochs=50, imgsz=640, resume=False ,device="cpu",batch = 16, amp = False,half = True)
if __name__ == "__main__":
    #model.info()
    #imgsz * multi_scale
    results = model.train(data=yaml_path, epochs=100, imgsz=800, 
                          resume=False ,device=0,batch = 0.4, amp = True,half = True, patience=10, 
                          rect = False, multi_scale=0.16)
    #results = model.train(data=yaml_path, epochs=100, imgsz=672, resume=False ,device='0' ,batch = 8, amp = False,half = True)