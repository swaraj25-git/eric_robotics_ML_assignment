
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "runs" / "yolo11n_baseline" /
    "weights" / "best.pt"
)

DATA_YAML = ROOT / "datasets" / "merged" / "data.yaml"

OUTPUT_DIR = ROOT / "results" / "optimization"

IMAGE_SIZE = 640
CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50

WARMUP_IMAGES = 5
BENCHMARK_ROUNDS = 2


# ==========================================
# LOAD TEST IMAGES
# ==========================================

def load_test_images():

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {DATA_YAML}"
        )

    with open(DATA_YAML, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dataset_root = Path(
        config.get("path", DATA_YAML.parent)
    )

    if not dataset_root.is_absolute():
        dataset_root = (DATA_YAML.parent / dataset_root).resolve()

    test_entry = config.get("test")

    if test_entry is None:
        raise ValueError(
            "No 'test' entry found in data.yaml."
        )

    if isinstance(test_entry, list):
        test_entries = test_entry
    else:
        test_entries = [test_entry]

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }

    image_paths = []

    for entry in test_entries:

        path = Path(entry)

        if not path.is_absolute():
            path = (dataset_root / path).resolve()

        if path.is_dir():

            image_paths.extend(
                p for p in path.rglob("*")
                if p.suffix.lower() in image_extensions
            )

        elif path.is_file() and path.suffix.lower() == ".txt":

            with open(path, "r", encoding="utf-8") as file:
                for line in file:

                    image_path = Path(line.strip())

                    if not image_path.is_absolute():
                        image_path = (
                            path.parent / image_path
                        ).resolve()

                    if image_path.is_file():
                        image_paths.append(image_path)

        elif path.is_file():

            if path.suffix.lower() in image_extensions:
                image_paths.append(path)

        else:
            raise FileNotFoundError(
                f"Test data path not found: {path}"
            )

    # Remove duplicates and sort for repeatability.
    image_paths = sorted(set(image_paths))

    if not image_paths:
        raise RuntimeError(
            "No test images found."
        )

    return image_paths


# ==========================================
# DEVICE SYNCHRONIZATION
# ==========================================

def synchronize(device):

    if device == 0:
        torch.cuda.synchronize()


# ==========================================
# BENCHMARK ONE DEVICE
# ==========================================

def benchmark_device(
    device,
    image_paths,
    rounds,
    warmup_count
):

    device_name = (
        torch.cuda.get_device_name(0)
        if device == 0
        else "CPU"
    )

    print("\n" + "=" * 60)
    print(f"BENCHMARKING: {device_name}")
    print("=" * 60)

    model = YOLO(str(MODEL_PATH))

    # ======================================
    # WARM-UP
    # ======================================

    print(f"\nWarming up with {warmup_count} images...")

    warmup_images = image_paths[
        :min(warmup_count, len(image_paths))
    ]

    for image_path in warmup_images:

        model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=IOU_THRESHOLD,
            device=device,
            verbose=False
        )

    synchronize(device)

    print("Warm-up completed.")

    # ======================================
    # MEASURED INFERENCE
    # ======================================

    latencies = []

    total_images = len(image_paths) * rounds

    print(
        f"\nProcessing {len(image_paths)} images "
        f"for {rounds} rounds..."
    )

    completed = 0

    for round_index in range(rounds):

        for image_path in image_paths:

            synchronize(device)

            start_time = time.perf_counter()

            model.predict(
                source=str(image_path),
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                iou=IOU_THRESHOLD,
                device=device,
                verbose=False
            )

            synchronize(device)

            end_time = time.perf_counter()

            latency_ms = (
                end_time - start_time
            ) * 1000.0

            latencies.append(latency_ms)

            completed += 1

        print(
            f"Round {round_index + 1}/{rounds} completed."
        )

    # ======================================
    # STATISTICS
    # ======================================

    average_latency = sum(latencies) / len(latencies)

    sorted_latencies = sorted(latencies)

    p95_index = min(
        int(0.95 * len(sorted_latencies)),
        len(sorted_latencies) - 1
    )

    p95_latency = sorted_latencies[p95_index]

    total_time = sum(latencies) / 1000.0

    fps = len(latencies) / total_time

    result = {
        "device": device_name,
        "precision": "FP32",
        "images_per_round": len(image_paths),
        "rounds": rounds,
        "total_inferences": completed,
        "average_latency_ms": round(average_latency, 3),
        "p95_latency_ms": round(p95_latency, 3),
        "fps": round(fps, 2)
    }

    print("\nRESULT:")
    print(f"Device: {device_name}")
    print(f"Average latency: {average_latency:.3f} ms")
    print(f"P95 latency: {p95_latency:.3f} ms")
    print(f"FPS: {fps:.2f}")

    del model

    if device == 0:
        torch.cuda.empty_cache()

    return result


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Limit test images. 0 uses the complete test set."
    )

    args = parser.parse_args()

    print("=" * 60)
    print("YOLO11n BASELINE PERFORMANCE BENCHMARK")
    print("=" * 60)

    # ======================================
    # VALIDATE MODEL
    # ======================================

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model_size_mb = (
        MODEL_PATH.stat().st_size / (1024 * 1024)
    )

    print(f"\nModel: {MODEL_PATH.name}")
    print(f"Model size: {model_size_mb:.2f} MB")
    print(f"Image size: {IMAGE_SIZE}")

    # ======================================
    # LOAD TEST IMAGES
    # ======================================

    image_paths = load_test_images()

    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]

    print(f"\nTest images: {len(image_paths)}")
    print(f"Benchmark rounds: {BENCHMARK_ROUNDS}")

    # ======================================
    # CPU BENCHMARK
    # ======================================

    cpu_result = benchmark_device(
        device="cpu",
        image_paths=image_paths,
        rounds=BENCHMARK_ROUNDS,
        warmup_count=WARMUP_IMAGES
    )

    # ======================================
    # GPU BENCHMARK
    # ======================================

    gpu_result = None

    if torch.cuda.is_available():

        gpu_result = benchmark_device(
            device=0,
            image_paths=image_paths,
            rounds=BENCHMARK_ROUNDS,
            warmup_count=WARMUP_IMAGES
        )

    else:

        print("\nCUDA unavailable. GPU benchmark skipped.")

    # ======================================
    # SAVE RESULTS
    # ======================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {
        "model": "YOLO11n",
        "model_path": str(MODEL_PATH),
        "model_size_mb": round(model_size_mb, 2),
        "image_size": IMAGE_SIZE,
        "confidence": CONFIDENCE,
        "iou": IOU_THRESHOLD,
        "test_images": len(image_paths),
        "benchmark_rounds": BENCHMARK_ROUNDS,
        "cpu": cpu_result,
        "gpu": gpu_result
    }

    output_file = (
        OUTPUT_DIR / "baseline_benchmark.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)
    print("BASELINE BENCHMARK SUMMARY")
    print("=" * 60)

    print(
        f"Model size: {model_size_mb:.2f} MB"
    )

    print(
        f"CPU FPS: {cpu_result['fps']:.2f}"
    )

    if gpu_result is not None:

        print(
            f"GPU FPS: {gpu_result['fps']:.2f}"
        )

    print(f"\nResults saved to:\n{output_file}")

    print("\nBASELINE BENCHMARK COMPLETED.")


if __name__ == "__main__":
    main()
