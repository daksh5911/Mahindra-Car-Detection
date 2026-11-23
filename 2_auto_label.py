import os
import shutil
import random
import cv2
from ultralytics import YOLO

box_finder = YOLO("yolov8n.pt")

raw_dir = "raw_dataset"
out_dir = "yolo_dataset"

classes = [
    "Mahindra Bolero",
    "Mahindra Scorpio N",
    "Mahindra Thar",
    "Mahindra XUV 3XO",
    "Mahindra XUV700"
]

for split in ["train", "val"]:
    os.makedirs(f"{out_dir}/images/{split}", exist_ok=True)
    os.makedirs(f"{out_dir}/labels/{split}", exist_ok=True)

print(f"Strict quality filtering & labeling for {len(classes)} Mahindra models...")

for class_id, class_name in enumerate(classes):
    folder = os.path.join(raw_dir, class_name)
    images = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    random.shuffle(images)

    valid_count = 0
    for img_name in images:
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w, _ = img.shape
        if w < 350 or h < 250:
            continue

        results = box_finder(img, verbose=False)[0]

        vehicle_boxes = []
        for box in results.boxes:
            if int(box.cls[0]) in [2, 5, 7] and float(box.conf[0]) > 0.55:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area_ratio = ((x2 - x1) * (y2 - y1)) / (w * h)
                if 0.22 <= area_ratio <= 0.90:
                    vehicle_boxes.append((area_ratio, (x1, y1, x2, y2)))

        # Only accept crystal-clear single-car photos
        if len(vehicle_boxes) != 1:
            continue

        x1, y1, x2, y2 = vehicle_boxes[0][1]
        xc = ((x1 + x2) / 2) / w
        yc = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h

        split = "train" if valid_count % 5 != 0 else "val"
        base_name = f"{class_name.replace(' ', '_')}_{valid_count}"
        valid_count += 1

        cv2.imwrite(f"{out_dir}/images/{split}/{base_name}.jpg", img)
        with open(f"{out_dir}/labels/{split}/{base_name}.txt", "w") as f:
            f.write(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    print(f"  -> {class_name}: {valid_count} high-purity images")

with open(f"{out_dir}/data.yaml", "w") as f:
    f.write("path: /content/yolo_dataset\n")
    f.write("train: images/train\n")
    f.write("val: images/val\n")
    f.write(f"nc: {len(classes)}\n")
    f.write(f"names: {classes}\n")

shutil.make_archive("yolo_dataset", "zip", out_dir)
print("\nSuccess! High-accuracy Mahindra 'yolo_dataset.zip' is ready.")