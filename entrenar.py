from ultralytics import YOLO
import shutil
import os

print("Iniciando entrenamiento...")
model = YOLO("yolov8n.pt")
# Entrenamos
model.train(data="data.yaml", epochs=50, imgsz=640)

print("Buscando el archivo best.pt en todo el sistema...")
encontrado = False
# Busca en todas las carpetas y subcarpetas
for root, dirs, files in os.walk("."):
    if "best.pt" in files:
        ruta_completa = os.path.join(root, "best.pt")
        print(f"¡Encontrado en: {ruta_completa}!")
        # Lo copia a la raíz
        shutil.copy(ruta_completa, "best.pt")
        encontrado = True
        break

if encontrado:
    print("✅ ¡Modelo copiado a la raíz con éxito!")
else:
    print("❌ No se encontró el archivo best.pt")
