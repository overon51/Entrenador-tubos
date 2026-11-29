from ultralytics import YOLO
import os

# 1. Buscamos el archivo data.yaml en la raíz
ruta_yaml = "data.yaml"

if not os.path.exists(ruta_yaml):
    print("❌ Error: No se encontró el archivo data.yaml en la raíz")
    exit(1)

print(f"✅ Usando el archivo: {ruta_yaml}")

# 2. Cargamos el modelo y entrenamos
model = YOLO("yolov8n.pt")
model.train(data=ruta_yaml, epochs=50, imgsz=640)
