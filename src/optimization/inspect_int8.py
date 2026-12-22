
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "runs/yolo11n_baseline/weights"
TEST_IMAGES = ROOT / "datasets/merged/test/images"

FP32 = WEIGHTS / "best_fp32.onnx"
INT8 = WEIGHTS / "best_int8_fp32_output.onnx"

# Find one test image
extensions = {".jpg", ".jpeg", ".png", ".bmp"}
images = sorted(
    p for p in TEST_IMAGES.iterdir()
    if p.suffix.lower() in extensions
)

if not images:
    raise RuntimeError(f"No test images found in {TEST_IMAGES}")

image_path = images[0]
print("Test image:", image_path.name)

# Match YOLO preprocessing
image = cv2.imread(str(image_path))
image = LetterBox(new_shape=(640, 640), auto=False)(image=image)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
image = np.expand_dims(image / 255.0, axis=0)

def inspect_model(model_path):
    print(f"\n--- {model_path.name} ---")

    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)

    session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"]
        )

    print("Input:", [
    (x.name, x.type, x.shape)
        for x in session.get_inputs()
    ])
    print("Output:", [
        (x.name, x.type, x.shape)
        for x in session.get_outputs()
    ])

    

    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: image})[0]

    print("Output shape:", output.shape)
    print("Output dtype:", output.dtype)
    print("All finite:", np.isfinite(output).all())
    print("Minimum:", float(np.min(output)))
    print("Maximum:", float(np.max(output)))
    print("Mean:", float(np.mean(output)))
    print("Non-zero values:", int(np.count_nonzero(output)))

    return output

fp32_output = inspect_model(FP32)
int8_output = inspect_model(INT8)

# print("\n--- OUTPUT COMPARISON ---")
# print("FP32 shape:", fp32_output.shape)
# print("INT8 shape:", int8_output.shape)

# if fp32_output.shape == int8_output.shape:
#     difference = np.abs(
#         fp32_output.astype(np.float32) -
#         int8_output.astype(np.float32)
#     )
#     print("Mean absolute difference:", float(np.mean(difference)))
#     print("Maximum absolute difference:", float(np.max(difference)))
# else:
#     print("Output shapes differ. Direct comparison is not possible.")

print("\n--- OUTPUT COMPARISON ---")

fp32 = fp32_output[0]
int8 = int8_output[0]

class_names = ["cone", "barrier", "stop_sign"]

for i, name in enumerate(class_names):
    channel = i + 4

    fp32_scores = fp32[channel]
    int8_scores = int8[channel]

    print(f"\nClass: {name}")

    print(
        f"FP32: max={fp32_scores.max():.4f}, "
        f"mean={fp32_scores.mean():.4f}, "
        f">0.25={np.sum(fp32_scores > 0.25)}"
    )

    print(
        f"INT8: max={int8_scores.max():.4f}, "
        f"mean={int8_scores.mean():.4f}, "
        f">0.25={np.sum(int8_scores > 0.25)}"
    )

    print(
        "FP32 top 5:",
        np.sort(fp32_scores)[-5:][::-1]
    )

    print(
        "INT8 top 5:",
        np.sort(int8_scores)[-5:][::-1]
    )

print("\n--- OVERALL COMPARISON ---")
difference = np.abs(fp32 - int8)

print("Mean absolute difference:", difference.mean())
print("Maximum absolute difference:", difference.max())
