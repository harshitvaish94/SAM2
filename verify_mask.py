import os
import cv2
import numpy as np

IMAGE_FOLDER = "yolo_dataset_health/images"
LABEL_FOLDER = "yolo_dataset_health/labels"
OUTPUT_FOLDER = "yolo_dataset_health/visualizations"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

for label_file in os.listdir(LABEL_FOLDER):
    base_name  = os.path.splitext(label_file)[0]
    image_path = os.path.join(IMAGE_FOLDER, base_name + ".png")
    label_path = os.path.join(LABEL_FOLDER, label_file)

    if not os.path.exists(image_path):
        continue

    image  = cv2.imread(image_path)
    img_h, img_w = image.shape[:2]

    with open(label_path) as f:
        lines = f.readlines()

    for line in lines:
        parts = list(map(float, line.strip().split()))
        coords = parts[1:]  # skip class id

        # Convert normalized points back to pixel coords
        points = []
        for i in range(0, len(coords), 2):
            px = int(coords[i]   * img_w)
            py = int(coords[i+1] * img_h)
            points.append([px, py])

        points = np.array(points, dtype=np.int32)

        # Draw filled polygon in green
        cv2.fillPoly(image, [points], color=(0, 255, 0))

        # Draw outline in bright green
        cv2.polylines(image, [points], isClosed=True,
                      color=(0, 200, 0), thickness=2)

    # Save visualization
    out_path = os.path.join(OUTPUT_FOLDER, base_name + "_viz.png")
    cv2.imwrite(out_path, image)
    print(f"Saved: {base_name}_viz.png")

print("\n✅ All visualizations saved to yolo_dataset/visualizations/")