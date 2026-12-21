
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import onnxruntime as ort


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

WEIGHTS_DIR = ROOT / "runs" / "yolo11n_baseline" / "weights"

DATASET_PATH = ROOT / "datasets" / "merged" / "test" / "images"

OUTPUT_PATH = ROOT / "results" / "optimization" / "fp32_fp16_benchmark.json"

MODELS = {
    "fp32": WEIGHTS_DIR / "best_fp32.onnx",
    "fp16": WEIGHTS_DIR / "best_fp16.onnx",
}

IMAGE_SIZE = 640
WARMUP_IMAGES = 10
ROUNDS = 3

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# INITIALIZE ONNX RUNTIME
# ============================================================

def initialize_runtime():

    print("\nInitializing ONNX Runtime")

    print("PyTorch CUDA:", torch.version.cuda)
    print("PyTorch cuDNN:", torch.backends.cudnn.version())
    print("ONNX Runtime:", ort.__version__)

    # Load CUDA/cuDNN DLLs from the PyTorch environment.
    ort.preload_dlls()

    available = ort.get_available_providers()

    print("Available providers:", available)

    if "CUDAExecutionProvider" not in available:
        raise RuntimeError(
            "CUDAExecutionProvider is unavailable."
        )

    return available


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    height, width = image.shape[:2]

    scale = min(
        IMAGE_SIZE / width,
        IMAGE_SIZE / height
    )

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    canvas = np.full(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        114,
        dtype=np.uint8
    )

    x_offset = (IMAGE_SIZE - new_width) // 2
    y_offset = (IMAGE_SIZE - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    canvas = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB
    )

    tensor = canvas.astype(np.float32) / 255.0

    tensor = np.transpose(tensor, (2, 0, 1))

    tensor = np.expand_dims(tensor, axis=0)

    return np.ascontiguousarray(tensor)


# ============================================================
# INPUT PRECISION DETECTION
# ============================================================

def get_input_dtype(session):

    input_type = session.get_inputs()[0].type

    if input_type == "tensor(float16)":
        return np.float16, "FP16"

    if input_type == "tensor(float)":
        return np.float32, "FP32"

    raise RuntimeError(
        f"Unsupported input precision: {input_type}"
    )


# ============================================================
# GPU SYNCHRONIZATION
# ============================================================

def synchronize(provider):

    if provider == "CUDAExecutionProvider":
        torch.cuda.synchronize()


# ============================================================
# BENCHMARK ONE MODEL ON ONE DEVICE
# ============================================================

def benchmark_model(model_name, model_path, provider, images):

    print("\n" + "=" * 60)
    print(f"MODEL: {model_name.upper()}")
    print(f"DEVICE: {provider}")
    print("=" * 60)

    # Create session.
    session = ort.InferenceSession(
        str(model_path),
        providers=[provider]
    )

    active_providers = session.get_providers()

    print("Active providers:", active_providers)

    if provider not in active_providers:
        raise RuntimeError(
            f"{provider} did not activate."
        )

    input_name = session.get_inputs()[0].name

    output_names = [
        output.name
        for output in session.get_outputs()
    ]

    input_dtype, precision = get_input_dtype(session)

    print("Detected precision:", precision)

    # --------------------------------------------------------
    # PREPROCESS IMAGES
    # --------------------------------------------------------

    tensors = [
        preprocess(image).astype(input_dtype)
        for image in images
    ]

    # --------------------------------------------------------
    # WARM-UP
    # --------------------------------------------------------

    print(f"Warm-up: {WARMUP_IMAGES} images")

    for tensor in tensors[:min(WARMUP_IMAGES, len(tensors))]:

        session.run(
            output_names,
            {input_name: tensor}
        )

    synchronize(provider)

    # --------------------------------------------------------
    # MEASURE INFERENCE
    # --------------------------------------------------------

    timings = []

    print(f"Benchmark rounds: {ROUNDS}")

    for round_index in range(ROUNDS):

        print(
            f"Round {round_index + 1}/{ROUNDS}"
        )

        for tensor in tensors:

            synchronize(provider)

            start = time.perf_counter()

            session.run(
                output_names,
                {input_name: tensor}
            )

            synchronize(provider)

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            timings.append(elapsed_ms)

    timings = np.asarray(
        timings,
        dtype=np.float64
    )

    average_latency = float(np.mean(timings))

    p95_latency = float(
        np.percentile(timings, 95)
    )

    fps = 1000.0 / average_latency

    model_size_mb = (
        model_path.stat().st_size / (1024 * 1024)
    )

    result = {
        "model": model_name.upper(),
        "precision": precision,
        "provider_requested": provider,
        "active_providers": active_providers,
        "model_size_mb": round(model_size_mb, 2),
        "images_per_round": len(images),
        "rounds": ROUNDS,
        "total_inferences": len(timings),
        "average_latency_ms": round(
            average_latency, 3
        ),
        "p95_latency_ms": round(
            p95_latency, 3
        ),
        "fps": round(fps, 2)
    }

    print("\nResult:")
    print(json.dumps(result, indent=4))

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="YOLO11n FP32 vs FP16 benchmark"
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=189
    )

    args = parser.parse_args()

    if args.max_images <= 0:
        raise ValueError(
            "--max-images must be greater than zero."
        )

    # --------------------------------------------------------
    # CHECK MODEL FILES
    # --------------------------------------------------------

    for name, path in MODELS.items():

        if not path.exists():
            raise FileNotFoundError(
                f"{name.upper()} model not found: {path}"
            )

    # --------------------------------------------------------
    # INITIALIZE RUNTIME
    # --------------------------------------------------------

    initialize_runtime()

    # --------------------------------------------------------
    # LOAD TEST IMAGES
    # --------------------------------------------------------

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    images = sorted(
        [
            path
            for path in DATASET_PATH.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )[:args.max_images]

    if not images:
        raise RuntimeError(
            "No test images found."
        )

    print("\n============================================")
    print("YOLO11n FP32 vs FP16 BENCHMARK")
    print("============================================")

    print("Images:", len(images))
    print("Image size:", IMAGE_SIZE)
    print("Warm-up images:", WARMUP_IMAGES)
    print("Rounds:", ROUNDS)

    # --------------------------------------------------------
    # RUN FOUR EXPERIMENTS
    # --------------------------------------------------------

    results = {
        "model": "YOLO11n",
        "format": "ONNX",
        "image_size": IMAGE_SIZE,
        "test_images": len(images),
        "warmup_images": WARMUP_IMAGES,
        "benchmark_rounds": ROUNDS,
        "models": {}
    }

    for model_name, model_path in MODELS.items():

        results["models"][model_name] = {}

        for provider in [
            "CPUExecutionProvider",
            "CUDAExecutionProvider"
        ]:

            result = benchmark_model(
                model_name,
                model_path,
                provider,
                images
            )

            results["models"][model_name][provider] = result

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # FINAL COMPARISON
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FP32 vs FP16 PERFORMANCE SUMMARY")
    print("=" * 75)

    print(
        f"{'MODEL':<10}"
        f"{'DEVICE':<12}"
        f"{'SIZE MB':<12}"
        f"{'LATENCY MS':<15}"
        f"{'P95 MS':<12}"
        f"{'FPS':<10}"
    )

    for model_name in ["fp32", "fp16"]:

        for provider in [
            "CPUExecutionProvider",
            "CUDAExecutionProvider"
        ]:

            r = results["models"][model_name][provider]

            device = (
                "CPU"
                if provider == "CPUExecutionProvider"
                else "RTX 4050"
            )

            print(
                f"{model_name.upper():<10}"
                f"{device:<12}"
                f"{r['model_size_mb']:<12}"
                f"{r['average_latency_ms']:<15}"
                f"{r['p95_latency_ms']:<12}"
                f"{r['fps']:<10}"
            )

    print("\nSaved results:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
