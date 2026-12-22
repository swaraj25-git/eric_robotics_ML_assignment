
from pathlib import Path
from collections import Counter

import onnx

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "runs/yolo11n_baseline/weights/best_int8.onnx"

model = onnx.load(str(MODEL))

print("Model:", MODEL.name)
print("\n--- Operator counts ---")

counts = Counter(node.op_type for node in model.graph.node)

for op, count in counts.most_common():
    print(f"{op}: {count}")

print("\n--- Quantization nodes ---")

for node in model.graph.node:
    if node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
        print(
            f"{node.op_type}: "
            f"inputs={list(node.input)} "
            f"outputs={list(node.output)}"
        )

print("\n--- Quantized initializers ---")

for initializer in model.graph.initializer:
    if initializer.data_type in {2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 16}:
        if "scale" in initializer.name.lower() or "zero" in initializer.name.lower():
            continue

        print(
            initializer.name,
            "dtype:",
            initializer.data_type,
            "shape:",
            list(initializer.dims),
        )
