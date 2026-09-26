from ultralytics import YOLO
import time

# Load the YOLOv8 model
#model = YOLO("yolov8n.pt")

# Export the model to NCNN format
#model.export(format="ncnn")  # creates '/yolov8n_ncnn_model'

# Load the exported NCNN model
#ncnn_model = YOLO("D:/Database/Project/YOLO/AutoDailyTKFM/model/best_ncnn_model")
ncnn_model = YOLO("D:/Database/Project/YOLO/AutoDailyTKFM/runs/detect/train4/weights/best_ncnn_model")
ncnn_model.task = 'detect' 
# Run inference
results = ncnn_model.track("D:/Database/Project/YOLO/AutoDailyTKFM/datasets/images/test/0055.png",save=False, show=True,conf = 0.6)
time.sleep(5)