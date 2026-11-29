from ultralytics import YOLO
import os
import shutil

# 1. Entrenamos el modelo
model = YOLO("yolov8n.pt")
model.train(data="data.yaml", epochs=50, imgsz=640, project=".", name="modelo_final")

# 2. Buscamos el best.pt y lo copiamos a la raíz
ruta_origen = "modelo_final/weights/best.pt"
if os.path.exists(ruta_origen):
    shutil.copy(ruta_origen, "best.pt")
    print("✅ ¡Modelo copiado a la raíz con éxito!")
else:
    print("❌ No se encontró el modelo en la ruta esperada")
