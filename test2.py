from ultralytics import YOLOE

# Initialize a YOLOE model
model = YOLOE("D:/AdminFiles/Download/yoloe-11m-seg.pt")

# Run prediction. No prompts required.
results = model.predict("D:/Database/Project/YOLO/AutoDailyTKFM/all_images/0014.jpg")

# Show results
results[0].show()