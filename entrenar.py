from ultralytics import YOLO

print("Iniciando entrenamiento...")
model = YOLO("yolov8n.pt")
# El truco está en el 'project' y 'name': le decimos que lo guarde en la raíz
model.train(data="data.yaml", epochs=50, imgsz=640, project=".", name="resultado")
print("Entrenamiento terminado.")
