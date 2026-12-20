
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "results/camera_calibration/images"

images = sorted(IMAGE_DIR.glob("*.jpg"))

print("=" * 55)
print("CALIBRATION IMAGE INSPECTION")
print("=" * 55)

print("Total images:", len(images))

dimensions = {}

for path in images:

    img = cv2.imread(str(path))

    if img is None:
        print("Unreadable:", path.name)
        continue

    h, w = img.shape[:2]

    dimensions[(w, h)] = dimensions.get((w, h), 0) + 1

    print(f"{path.name}: {w} x {h}")

print("\nIMAGE RESOLUTION DISTRIBUTION:")

for resolution, count in dimensions.items():
    print(f"{resolution}: {count} images")

print("\nINSPECTION COMPLETED")
