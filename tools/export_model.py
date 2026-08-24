from ultralytics import YOLO

# Create a model
#model = YOLO("D:/Database/Project/YOLO/AutoDailyTKFM/model/best.pt")  # load a custom model
model = YOLO("D:\\Project\\YoloModel\\bh3_26062401\\best_txt.pt")  # load a custom model
# Export the model to NCNN with arguments
model.export(format='onnx',half=True,imgsz=800 )
#model.export(format='ncnn',imgsz=640, half = True)
#pnnx ./best.pt inputshape=[1,3,480,480] inputshape2=[1,3,960,960]

#ncnn_model = YOLO("./best_ncnn_model")

#results = ncnn_model("D:/Database/Project/YOLO/AutoDailyTKFM/datasets/images/test/0055.png")


# import torch
# import torchvision.models as models
# import pnnx

# model = YOLO("D:/Database/Project/YOLO/AutoDailyTKFM/model/best.pt")
# model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

# x = torch.rand(1, 3, 640, 640)

# opt_model = pnnx.export(model, "D:/Database/Project/YOLO/AutoDailyTKFM/model/resnet18.pt", x)

# use tuple for model with multiple inputs
# opt_model = pnnx.export(model, "resnet18.pt", (x, y, z))