from ultralytics import YOLO
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

model = YOLO("yolov8m.pt")

model.train(
    data="/home/berk/mth423/data/yolo_dataset/dataset.yaml",
    epochs=50,
    imgsz=1280,
    batch=16,
    workers=4,
    project="/home/berk/mth423/runs",
    name="yolov8m_mth423",
    patience=15,
    device=0,
    cos_lr=True,
    close_mosaic=10,
    amp=True,
)
