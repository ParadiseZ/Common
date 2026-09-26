from ultralytics import YOLO
import glob
import time
# Load a model
model = YOLO("D:/Database/Project/YOLO/train_res_model/TKFM_25053102_15_80_v11_640_30/best.pt")  # load a custom model
#model = YOLO("D:/Database/Project/YOLO/AutoDailyTKFM/runs/detect/train2/weights/best.pt")
#model = YOLO("C:/Users/PA/xanylabeling_data/models/yolox_s-r20230520/yolox_s.onnx")
#model = YOLO("D:/Database/Project/YOLO/AutoDailyTKFM/yolo11n-seg.pt")
imgs = list()
inferNumber = 0
maxInferNumber = 1
def show(results):
    for result in results:
        boxes = result.boxes  # Boxes object for bounding box outputs
        masks = result.masks  # Masks object for segmentation masks outputs
        keypoints = result.keypoints  # Keypoints object for pose outputs
        probs = result.probs  # Probs object for classification outputs
        obb = result.obb  # Oriented boxes object for OBB outputs
        result.show()  # display to screen
        #result.save(filename="result.jpg")  # save to disk

# Run batched inference on a list of images
imgPath = 'D:/Database/Project/YOLO/AutoDailyTKFM/datasets/val/images'
imgPath = 'D:/Database/Project/YOLO/images/TKFM_test'

for imagePath in glob.glob(imgPath + "/*.jpg"):
    if inferNumber < maxInferNumber:
        model.predict(imagePath, save=False, show=True, imgsz=640, conf=0.2)
        inferNumber = inferNumber+1
        time.sleep(3)
    else:
        break
    # if imagePath=='D:/Database/Project/YOLO/AutoDailyTKFM/datasets/images/val/4.png':
    #     model.predict(imagePath, save=False, show=True, imgsz=576, conf=0.2)
    #     time.sleep(5)
    # else:
    #     print(imagePath)
    #inferNumber = inferNumber+1
    #time.sleep(5)


#results = model(imgs)
#show(results)