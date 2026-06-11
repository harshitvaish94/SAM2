import sys
sys.path.append("sam2")

import json
import os
import cv2
import torch
import numpy as np
import shutil
from collections import defaultdict

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# -------------------------
# PATHS — ONLY CHANGE THESE
# -------------------------
JSON_PATH     = "instances_default_health.json"
IMAGE_FOLDER  = "new_images"
OUTPUT_FOLDER = "yolo_dataset_health"

CONFIG     = "configs/sam2/sam2_hiera_l.yaml"
CHECKPOINT = "sam2/checkpoints/sam2_hiera_l.pt"

# -------------------------
# CREATE YOLO FOLDER STRUCTURE
# -------------------------
IMAGES_OUT = os.path.join(OUTPUT_FOLDER, "images")
LABELS_OUT = os.path.join(OUTPUT_FOLDER, "labels")
MASKS_OUT  = os.path.join(OUTPUT_FOLDER, "masks")

os.makedirs(IMAGES_OUT, exist_ok=True)
os.makedirs(LABELS_OUT, exist_ok=True)
os.makedirs(MASKS_OUT,  exist_ok=True)

# -------------------------
# LOAD SAM2
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model     = build_sam2(CONFIG, CHECKPOINT, device=device)
predictor = SAM2ImagePredictor(model)

# -------------------------
# LOAD CVAT JSON
# -------------------------
with open(JSON_PATH) as f:
    data = json.load(f)

images_info = {img["id"]: img for img in data["images"]}

anns_by_image = defaultdict(list)
for ann in data["annotations"]:
    anns_by_image[ann["image_id"]].append(ann)

print(f"Total images with annotations: {len(anns_by_image)}")

# -------------------------
# PROCESS EACH IMAGE
# -------------------------
for image_id, annotations in anns_by_image.items():

    img_info        = images_info[image_id]
    file_name       = img_info["file_name"]
    file_name_clean = os.path.basename(file_name)        # e.g. tile_18.png
    base_name       = os.path.splitext(file_name_clean)[0]  # e.g. tile_18
    image_path      = os.path.join(IMAGE_FOLDER, file_name_clean)

    if not os.path.exists(image_path):
        print(f"WARNING: Image not found: {image_path}")
        continue

    image     = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_h, img_w = image.shape[:2]

    print(f"\nProcessing: {file_name_clean} ({len(annotations)} plants)")

    predictor.set_image(image_rgb)

    label_path = os.path.join(LABELS_OUT, base_name + ".txt")
    yolo_lines = []

    for ann in annotations:
        bbox = ann["bbox"]
        x, y, w, h = bbox

        if w <= 0 or h <= 0:
            print(f"  Skipping annotation {ann['id']} — invalid bbox")
            continue

        box = np.array([[x, y, x + w, y + h]])

        masks, scores, _ = predictor.predict(
            box=box,
            multimask_output=False
        )

        mask = masks[0].astype(np.uint8)

        # Save mask
        mask_name = f"{base_name}_{ann['id']}.png"
        mask_path = os.path.join(MASKS_OUT, mask_name)
        cv2.imwrite(mask_path, mask * 255)

        # Extract polygon
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            print(f"  No contour found for annotation {ann['id']}")
            continue

        largest = max(contours, key=cv2.contourArea)
        epsilon = 0.005 * cv2.arcLength(largest, True)
        approx  = cv2.approxPolyDP(largest, epsilon, True)

        if len(approx) < 3:
            print(f"  Polygon too small for annotation {ann['id']}")
            continue

        points = approx.reshape(-1, 2)
        norm_points = []
        for px, py in points:
            nx = round(float(px) / img_w, 6)
            ny = round(float(py) / img_h, 6)
            nx = max(0.0, min(1.0, nx))
            ny = max(0.0, min(1.0, ny))
            norm_points.extend([nx, ny])

        line = "0 " + " ".join(map(str, norm_points))
        yolo_lines.append(line)

        print(f"  ✓ Plant {ann['id']} → {len(approx)} polygon points")

    if yolo_lines:
        with open(label_path, "w") as f:
            f.write("\n".join(yolo_lines))
        print(f"  Saved label: {base_name}.txt ({len(yolo_lines)} plants)")

    shutil.copy(image_path, os.path.join(IMAGES_OUT, file_name_clean))

# -------------------------
# SAVE MAPPING JSON
# -------------------------
mapping = {}
for image_id, annotations in anns_by_image.items():
    file_name       = images_info[image_id]["file_name"]
    file_name_clean = os.path.basename(file_name)
    base_name       = os.path.splitext(file_name_clean)[0]
    mapping[base_name] = []
    for line_idx, ann in enumerate(annotations):
        mapping[base_name].append({
            "line_number": line_idx,
            "plant_id"   : ann["id"],
            "bbox"       : ann["bbox"]
        })

mapping_path = os.path.join(OUTPUT_FOLDER, "mapping.json")
with open(mapping_path, "w") as f:
    json.dump(mapping, f, indent=2)

# -------------------------
# CREATE dataset.yaml
# -------------------------
yaml_content = f"""path: {os.path.abspath(OUTPUT_FOLDER)}
train: images
val: images

nc: 1
names:
  0: plant
"""

yaml_path = os.path.join(OUTPUT_FOLDER, "dataset.yaml")
with open(yaml_path, "w") as f:
    f.write(yaml_content)

print("\n" + "="*50)
print("✅ HEALTH DATASET READY FOR YOLOV8!")
print(f"📁 Output folder : {OUTPUT_FOLDER}/")
print(f"🖼  Images        : {IMAGES_OUT}/")
print(f"🏷  Labels        : {LABELS_OUT}/")
print(f"🎭 Masks          : {MASKS_OUT}/")
print(f"🗺  Mapping        : {mapping_path}")
print(f"📄 dataset.yaml  : {yaml_path}")
print("="*50)