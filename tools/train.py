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

if __name__ == "__main__":
    #model.info()
    #imgsz * multi_scale
    results = model.train(data=yaml_path, epochs=100, imgsz=800, 
                          resume=False ,device=0,batch = 0.4, amp = True,half = True, patience=10, 
                          rect = False, multi_scale=0.16)
    #results = model.train(data=yaml_path, epochs=100, imgsz=672, resume=False ,device='0' ,batch = 8, amp = False,half = True)