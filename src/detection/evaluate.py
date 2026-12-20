
from pathlib import Path
from ultralytics import YOLO
import json

# ==========================================
# CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[2]

WEIGHTS = (
    ROOT_DIR
    / "runs"
    / "yolo11n_baseline"
    / "weights"
    / "best.pt"
)

DATA_YAML = (
    ROOT_DIR
    / "datasets"
    / "merged"
    / "data.yaml"
)

OUTPUT_DIR = ROOT_DIR / "results" / "evaluation"

IMG_SIZE = 640
BATCH_SIZE = 16
DEVICE = 0

# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 55)
    print("YOLO11n TEST DATASET EVALUATION")
    print("=" * 55)

    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Weights missing: {WEIGHTS}")

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset YAML missing: {DATA_YAML}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(WEIGHTS))

    print("\nEvaluating on independent TEST split...")

    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=0,
        plots=True,
        verbose=True,
        project=str(OUTPUT_DIR),
        name="yolo11n_test",
        exist_ok=True
    )

    print("\n" + "=" * 55)
    print("FINAL TEST RESULTS")
    print("=" * 55)

    results = {
        "model": "YOLO11n",
        "dataset": "merged_robotics_dataset",
        "split": "test",
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map)
    }

    for key, value in results.items():
        print(f"{key}: {value}")

    report_path = OUTPUT_DIR / "test_metrics.json"

    with open(report_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\nTest evaluation completed.")
    print("Results:", OUTPUT_DIR / "yolo11n_test")
    print("Metrics:", report_path)


if __name__ == "__main__":
    main()
