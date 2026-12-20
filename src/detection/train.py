
from pathlib import Path
from ultralytics import YOLO
import torch
import multiprocessing


def main():

    # ------------------------------------------------
    # PROJECT CONFIGURATION
    # ------------------------------------------------

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    DATA_YAML = (
        PROJECT_ROOT /
        "datasets" /
        "merged" /
        "data.yaml"
    )

    WEIGHTS = (
        PROJECT_ROOT /
        "weights" /
        "yolo11n.pt"
    )

    RUNS_DIR = PROJECT_ROOT / "runs"

    # ------------------------------------------------
    # GPU CHECK
    # ------------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable!")

    print("=" * 55)
    print("ERIC ROBOTICS - OBJECT DETECTION TRAINING")
    print("=" * 55)

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3,
            2
        ),
        "GB"
    )

    # ------------------------------------------------
    # FILE CHECK
    # ------------------------------------------------

    assert DATA_YAML.exists(), "Dataset YAML missing!"
    assert WEIGHTS.exists(), "Pretrained weights missing!"

    # ------------------------------------------------
    # LOAD MODEL
    # ------------------------------------------------

    model = YOLO(str(WEIGHTS))

    # ------------------------------------------------
    # TRAINING
    # ------------------------------------------------

    results = model.train(

        data=str(DATA_YAML),

        epochs=100,

        imgsz=640,

        batch=8,

        device=0,

        # Windows-safe: disable multiprocessing workers.
        workers=0,

        optimizer="auto",

        patience=20,

        seed=42,

        deterministic=True,

        pretrained=True,

        cos_lr=True,

        close_mosaic=10,

        amp=True,

        cache=False,

        project=str(RUNS_DIR),

        name="yolo11n_baseline",

        exist_ok=True,

        save=True,

        save_period=10,

        plots=True,

        verbose=True
    )

    print("\n" + "=" * 55)
    print("TRAINING COMPLETED")
    print("=" * 55)

    print(
        "Best weights:",
        RUNS_DIR /
        "yolo11n_baseline" /
        "weights" /
        "best.pt"
    )


# ----------------------------------------------------
# CRITICAL WINDOWS MULTIPROCESSING PROTECTION
# ----------------------------------------------------

if __name__ == "__main__":

    multiprocessing.freeze_support()

    main()
