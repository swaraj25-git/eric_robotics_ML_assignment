
from pathlib import Path
from ultralytics import YOLO
import cv2

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

WEIGHTS = ROOT / "runs/yolo11n_baseline/weights/best.pt"

TEST_IMAGES = ROOT / "datasets/merged/test/images"

OUTPUT = ROOT / "results/inference"

CONFIDENCE = 0.25
IOU = 0.45
IMG_SIZE = 640
DEVICE = 0

# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 55)
    print("ERIC ROBOTICS - OBJECT DETECTION")
    print("=" * 55)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(WEIGHTS))

    image_files = list(TEST_IMAGES.glob("*"))

    image_files = [
        p for p in image_files
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    print(f"Total test images: {len(image_files)}")

    results = model.predict(
        source=str(TEST_IMAGES),
        imgsz=IMG_SIZE,
        conf=CONFIDENCE,
        iou=IOU,
        device=DEVICE,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(OUTPUT),
        name="yolo11n_predictions",
        exist_ok=True,
        verbose=True
    )

    print("\n" + "=" * 55)
    print("INFERENCE SUMMARY")
    print("=" * 55)

    total_detections = 0

    for result in results:

        count = len(result.boxes)
        total_detections += count

        print(f"\nImage: {Path(result.path).name}")

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = model.names[class_id]

            print(
                f"  {class_name}: "
                f"confidence={confidence:.3f}"
            )

    print("\nTotal detections:", total_detections)
    print("Output directory:", OUTPUT / "yolo11n_predictions")
    print("\nInference completed successfully.")


if __name__ == "__main__":
    main()
