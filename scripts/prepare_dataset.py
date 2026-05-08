import json
import os
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
import shutil
import yaml

DATA_ROOT   = Path("/home/berk/mth423/data/archive")
TRAIN_IMGS  = DATA_ROOT / "train/images"
JSON_FILE   = DATA_ROOT / "train/train_data.json"
OUTPUT_ROOT = Path("/home/berk/mth423/data/yolo_dataset")
VAL_RATIO   = 0.1
SEED        = 42

CLASS_MAP = {"car": 0, "pedestrian": 1, "traffic sign": 2}

def convert():
    with open(JSON_FILE) as f:
        data = json.load(f)

    for split in ["train", "val"]:
        (OUTPUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_data, val_data = train_test_split(data, test_size=VAL_RATIO, random_state=SEED)
    print(f"Train: {len(train_data)} | Val: {len(val_data)}")

    for split, items in [("train", train_data), ("val", val_data)]:
        skipped = 0
        for item in items:
            img_name = item["name"]
            src = TRAIN_IMGS / img_name
            if not src.exists():
                skipped += 1
                continue

            # Gerçek imaj boyutunu al
            with Image.open(src) as img:
                img_w, img_h = img.size

            shutil.copy2(src, OUTPUT_ROOT / "images" / split / img_name)

            label_path = OUTPUT_ROOT / "labels" / split / (Path(img_name).stem + ".txt")
            lines = []
            for ann in item.get("labels", []):
                cls_id = CLASS_MAP.get(ann["category"])
                if cls_id is None:
                    continue
                b = ann["box2d"]
                cx = (b["x1"] + b["x2"]) / 2 / img_w
                cy = (b["y1"] + b["y2"]) / 2 / img_h
                w  = (b["x2"] - b["x1"]) / img_w
                h  = (b["y2"] - b["y1"]) / img_h
                cx, cy, w, h = [max(0.0, min(1.0, v)) for v in [cx, cy, w, h]]
                if w > 0 and h > 0:
                    lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            with open(label_path, "w") as f:
                f.write("\n".join(lines))

        print(f"  {split}: {skipped} skipped")

    yaml_data = {
        "path": str(OUTPUT_ROOT.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "nc":    3,
        "names": ["car", "pedestrian", "traffic sign"],
    }
    with open(OUTPUT_ROOT / "dataset.yaml", "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False)
    print(f"\nYAML saved: {OUTPUT_ROOT}/dataset.yaml")
    print("Done!")

if __name__ == "__main__":
    convert()
