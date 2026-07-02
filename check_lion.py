from ultralytics import YOLO
import os

model_path = r"C:\Users\vikram\Desktop\wildwatch\wildwatch\datasets_hub\LION\best.pt"
if os.path.exists(model_path):
    model = YOLO(model_path)
    print(f"Classes: {model.names}")
else:
    print("Model not found")
