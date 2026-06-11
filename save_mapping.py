import json
import os
from collections import defaultdict

JSON_PATH = "instances_default.json"
OUTPUT = "yolo_dataset/mapping.json"

with open(JSON_PATH) as f:
    data = json.load(f)

images_info = {img["id"]: img for img in data["images"]}

anns_by_image = defaultdict(list)
for ann in data["annotations"]:
    anns_by_image[ann["image_id"]].append(ann)

mapping = {}

for image_id, annotations in anns_by_image.items():
    file_name = images_info[image_id]["file_name"]
    base_name = os.path.splitext(file_name)[0]

    mapping[base_name] = []
    for line_idx, ann in enumerate(annotations):
        mapping[base_name].append({
            "line_number": line_idx,      # line in .txt file (0-based)
            "plant_id": ann["id"],         # original CVAT plant ID
            "bbox": ann["bbox"]            # original bounding box
        })

with open(OUTPUT, "w") as f:
    json.dump(mapping, f, indent=2)

print("✅ Mapping saved to yolo_dataset/mapping.json")