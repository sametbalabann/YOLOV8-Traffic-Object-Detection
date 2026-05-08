from ultralytics import YOLO
import os
import random
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

MODEL_PATH = "/home/berk/mth423/runs/yolov8m_mth423/weights/best.pt"
TEST_DIR   = Path("/home/berk/mth423/data/archive/test/images")
OUT_DIR    = Path("/home/berk/mth423/submissions/visuals")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_PATH)

# Rastgele 20 test imajı seç
img_list = list(TEST_DIR.glob("*.jpg"))
samples  = random.sample(img_list, min(20, len(img_list)))

for img_path in samples:
    results = model(str(img_path), conf=0.25, verbose=False)
    results[0].save(filename=str(OUT_DIR / img_path.name))

print(f"Görseller kaydedildi: {OUT_DIR}")
