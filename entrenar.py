from ultralytics import YOLO
import os

# 1. Buscamos el archivo data.yaml en cualquier carpeta
ruta_yaml = None
for root, dirs, files in os.walk("."):
    if "data.yaml" in files:
        ruta_yaml = os.path.join(root, "data.yaml")
        break

if not ruta_yaml:
    print("❌ Error: No se encontró el archivo data.yaml")
    exit(1)

print(f"✅ Usando el archivo: {ruta_yaml}")

# 2. Cargamos el modelo y entrenamos
model = YOLO("yolov8n.pt")
model.train(data=ruta_yaml, epochs=50, imgsz=640)
