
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

MODEL_PATH = (
    ROOT / "runs" / "yolo11n_baseline" / "weights" / "best.onnx"
)

DATASET_PATH = (
    ROOT / "datasets" / "merged" / "test" / "images"
)

OUTPUT_PATH = (
    ROOT / "results" / "optimization" / "onnx_benchmark.json"
)

IMAGE_SIZE = 640
WARMUP_IMAGES = 10
ROUNDS = 3

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# CUDA / CUDNN DLL INITIALIZATION
# ============================================================

def initialize_onnx_runtime():

    print("\nInitializing ONNX Runtime...")

    print("PyTorch CUDA:", torch.version.cuda)
    print("PyTorch cuDNN:", torch.backends.cudnn.version())
    print("ONNX Runtime:", ort.__version__)

    # Load CUDA and cuDNN DLLs from the PyTorch environment.
    ort.preload_dlls()

    available = ort.get_available_providers()

    print("Available providers:", available)

    if "CUDAExecutionProvider" not in available:
        raise RuntimeError(
            "CUDAExecutionProvider is unavailable. "
            "Check your ONNX Runtime GPU installation."
        )

    return available


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    height, width = image.shape[:2]

    # Maintain aspect ratio.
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

    # YOLO-style letterbox padding.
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

    # BGR to RGB.
    canvas = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB
    )

    # Normalize to FP32.
    tensor = canvas.astype(np.float32) / 255.0

    # HWC -> CHW -> BCHW.
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)

    return np.ascontiguousarray(tensor)


# ============================================================
# CUDA SYNCHRONIZATION
# ============================================================

def synchronize_cuda(provider):

    if provider == "CUDAExecutionProvider":
        # Synchronize the GPU before recording elapsed time.
        torch.cuda.synchronize()


# ============================================================
# BENCHMARK FUNCTION
# ============================================================

def benchmark(provider, images):

    print(f"\nStarting benchmark: {provider}")

    if provider == "CUDAExecutionProvider":

        session_providers = [
            "CUDAExecutionProvider"
        ]

    else:

        session_providers = [
            "CPUExecutionProvider"
        ]

    # Create ONNX Runtime session.
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=session_providers
    )

    active_providers = session.get_providers()

    print("Active providers:", active_providers)

    if (
        provider == "CUDAExecutionProvider"
        and "CUDAExecutionProvider" not in active_providers
    ):
        raise RuntimeError(
            "CUDAExecutionProvider was requested "
            "but is not active."
        )

    input_name = session.get_inputs()[0].name

    output_names = [
        output.name
        for output in session.get_outputs()
    ]

    # Preprocess images once so preprocessing does not
    # contribute to the measured ONNX inference latency.
    print("Preprocessing test images...")

    tensors = [
        preprocess(image_path)
        for image_path in images
    ]

    # --------------------------------------------------------
    # WARM-UP
    # --------------------------------------------------------

    print(f"Running {WARMUP_IMAGES} warm-up inferences...")

    warmup_count = min(WARMUP_IMAGES, len(tensors))

    for tensor in tensors[:warmup_count]:

        session.run(
            output_names,
            {input_name: tensor}
        )

    synchronize_cuda(provider)

    # --------------------------------------------------------
    # TIMED INFERENCE
    # --------------------------------------------------------

    timings = []

    print(f"Running {ROUNDS} benchmark rounds...")

    for round_index in range(ROUNDS):

        print(
            f"Round {round_index + 1}/{ROUNDS}"
        )

        for tensor in tensors:

            synchronize_cuda(provider)

            start_time = time.perf_counter()

            session.run(
                output_names,
                {input_name: tensor}
            )

            synchronize_cuda(provider)

            elapsed_ms = (
                time.perf_counter() - start_time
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

    result = {

        "provider_requested": provider,

        "active_providers": active_providers,

        "precision": "FP32",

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

    print("\nBenchmark result:")

    print(
        json.dumps(
            result,
            indent=4
        )
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="YOLO11n ONNX Runtime CPU/GPU Benchmark"
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=189,
        help="Maximum number of test images"
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"ONNX model not found: {MODEL_PATH}"
        )

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Test image directory not found: {DATASET_PATH}"
        )

    if args.max_images <= 0:

        raise ValueError(
            "--max-images must be greater than zero"
        )

    # --------------------------------------------------------
    # INITIALIZE RUNTIME
    # --------------------------------------------------------

    available_providers = initialize_onnx_runtime()

    # --------------------------------------------------------
    # LOAD TEST IMAGES
    # --------------------------------------------------------

    images = sorted(
        [
            path
            for path in DATASET_PATH.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )

    images = images[:args.max_images]

    if not images:

        raise RuntimeError(
            "No test images found."
        )

    print("\n====================================")
    print("YOLO11n ONNX BENCHMARK")
    print("====================================")

    print("Model:", MODEL_PATH)
    print("Image size:", IMAGE_SIZE)
    print("Test images:", len(images))
    print("Benchmark rounds:", ROUNDS)
    print("Warm-up images:", WARMUP_IMAGES)

    # --------------------------------------------------------
    # MODEL SIZE
    # --------------------------------------------------------

    model_size_mb = (
        MODEL_PATH.stat().st_size
        / (1024 * 1024)
    )

    # --------------------------------------------------------
    # CPU BENCHMARK
    # --------------------------------------------------------

    cpu_results = benchmark(
        "CPUExecutionProvider",
        images
    )

    # --------------------------------------------------------
    # GPU BENCHMARK
    # --------------------------------------------------------

    if "CUDAExecutionProvider" in available_providers:

        gpu_results = benchmark(
            "CUDAExecutionProvider",
            images
        )

    else:

        gpu_results = {
            "error": "CUDAExecutionProvider unavailable"
        }

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    results = {

        "model": "YOLO11n",

        "format": "ONNX",

        "precision": "FP32",

        "model_size_mb": round(
            model_size_mb, 2
        ),

        "image_size": IMAGE_SIZE,

        "test_images": len(images),

        "warmup_images": WARMUP_IMAGES,

        "benchmark_rounds": ROUNDS,

        "cpu": cpu_results,

        "gpu": gpu_results

    }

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
    # DISPLAY SUMMARY
    # --------------------------------------------------------

    print("\n====================================")
    print("FINAL BENCHMARK SUMMARY")
    print("====================================")

    print(
        f"Model size: {model_size_mb:.2f} MB"
    )

    print(
        f"CPU latency: "
        f"{cpu_results['average_latency_ms']} ms"
    )

    print(
        f"CPU FPS: "
        f"{cpu_results['fps']}"
    )

    if "fps" in gpu_results:

        print(
            f"GPU latency: "
            f"{gpu_results['average_latency_ms']} ms"
        )

        print(
            f"GPU FPS: "
            f"{gpu_results['fps']}"
        )

    print("\nResults saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":

    main()
