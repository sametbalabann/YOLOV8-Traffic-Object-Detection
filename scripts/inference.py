from ultralytics import YOLO
import os
import csv
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

MODEL_PATH   = "/home/berk/mth423/runs/yolov8m_mth423/weights/best.pt"
TEST_DIR     = Path("/home/berk/mth423/data/archive/test/images")
TEMPLATE_CSV = "/home/berk/mth423/data/submission_template.csv"
OUTPUT_CSV   = "/home/berk/mth423/submissions/submission.csv"
CONF_THRESH  = 0.25

CLASS_NAMES = {0: "car", 1: "pedestrian", 2: "traffic sign"}

os.makedirs("/home/berk/mth423/submissions", exist_ok=True)

# Template'den img sıralamasını al
import pandas as pd
template = pd.read_csv(TEMPLATE_CSV)

model = YOLO(MODEL_PATH)

results_dict = {}
img_list = list(TEST_DIR.glob("*.jpg")) + list(TEST_DIR.glob("*.png"))
print(f"Test images: {len(img_list)}")

for img_path in img_list:
    results = model(str(img_path), conf=CONF_THRESH, verbose=False)[0]
    boxes = results.boxes

    if boxes is None or len(boxes) == 0:
        results_dict[img_path.name] = "NoPred"
        continue

    preds = []
    for box in boxes:
        cls_id = int(box.cls.item())
        conf   = float(box.conf.item())
        x1, y1, x2, y2 = box.xyxyn[0].tolist()  # normalized
        cls_name = CLASS_NAMES[cls_id]
        preds.append(f"{cls_name} {conf:.3f} {x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f}")

    results_dict[img_path.name] = " ".join(preds)

# Template sırasına göre yaz
rows = []
for _, row in template.iterrows():
    img_name = row["img_name"]
    pred = results_dict.get(img_name, "NoPred")
    rows.append({"ID": row["ID"], "img_name": img_name, "PredictionString": pred})

df_out = pd.DataFrame(rows)
df_out.to_csv(OUTPUT_CSV, index=False)
print(f"Submission saved: {OUTPUT_CSV}")
print(f"Total: {len(df_out)} rows")
print(f"NoPred: {(df_out['PredictionString'] == 'NoPred').sum()}")
