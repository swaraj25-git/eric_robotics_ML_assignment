
from pathlib import Path
import argparse
import random

import cv2
import numpy as np
import yaml
import onnx

from ultralytics.data.augment import LetterBox
from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    CalibrationMethod,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = PROJECT_ROOT / "runs" / "yolo11n_baseline" / "weights"
DATA_YAML = PROJECT_ROOT / "datasets" / "merged" / "data.yaml"


class YOLOCalibrationReader(CalibrationDataReader):

    def __init__(self, image_paths, input_name, image_size=640):
        self.image_paths = image_paths
        self.input_name = input_name
        self.image_size = image_size
        self.index = 0

        self.letterbox = LetterBox(
            new_shape=(image_size, image_size),
            auto=False,
            stride=32,
        )

    def get_next(self):

        while self.index < len(self.image_paths):

            image_path = self.image_paths[self.index]
            self.index += 1

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            image = self.letterbox(image=image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            image = image.transpose(2, 0, 1)
            image = np.ascontiguousarray(image, dtype=np.float32)
            image /= 255.0

            image = np.expand_dims(image, axis=0)

            return {self.input_name: image}

        return None

    def rewind(self):
        self.index = 0


def get_training_images():

    with open(DATA_YAML, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    dataset_root = Path(data.get("path", DATA_YAML.parent))

    if not dataset_root.is_absolute():
        dataset_root = (PROJECT_ROOT / dataset_root).resolve()

    train_path = Path(data["train"])

    if not train_path.is_absolute():
        train_path = (dataset_root / train_path).resolve()

    if train_path.is_dir():

        image_paths = [
            p for p in train_path.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]

    elif train_path.is_file():

        image_paths = [
            Path(line.strip())
            for line in train_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    else:
        raise FileNotFoundError(
            f"Training image path not found: {train_path}"
        )

    return sorted(image_paths)


def get_output_producer_nodes(model):

    output_names = {
        output.name for output in model.graph.output
    }

    producer_nodes = []

    for node in model.graph.node:

        if any(output in output_names for output in node.output):

            if node.name:
                producer_nodes.append(node.name)
            else:
                raise RuntimeError(
                    "The output-producing ONNX node has no name. "
                    "Cannot safely exclude it from quantization."
                )

    if not producer_nodes:
        raise RuntimeError(
            "Could not identify the node producing the model output."
        )

    return producer_nodes


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--num-calib",
        type=int,
        default=300,
    )

    args = parser.parse_args()

    input_model = WEIGHTS_DIR / "best_fp32.onnx"

    # Save as a separate model. Do not overwrite the previous INT8 model.
    output_model = WEIGHTS_DIR / "best_int8_fp32_output.onnx"

    if not input_model.exists():
        raise FileNotFoundError(
            f"FP32 ONNX model not found: {input_model}"
        )

    print("Loading FP32 ONNX model...")

    model = onnx.load(str(input_model))
    onnx.checker.check_model(model)

    input_name = model.graph.input[0].name

    # Identify the final node producing the detection output.
    output_nodes_to_exclude = get_output_producer_nodes(model)

    print("\nDetection output nodes excluded from quantization:")

    for node_name in output_nodes_to_exclude:
        print(" -", node_name)

    image_paths = get_training_images()

    if not image_paths:
        raise RuntimeError(
            "No training images found for calibration."
        )

    random.seed(42)
    random.shuffle(image_paths)

    selected_images = image_paths[
        :min(args.num_calib, len(image_paths))
    ]

    print(f"\nAvailable training images: {len(image_paths)}")
    print(f"Calibration images selected: {len(selected_images)}")
    print(f"Input model: {input_model}")
    print(f"Output model: {output_model}")

    calibration_reader = YOLOCalibrationReader(
        selected_images,
        input_name,
        image_size=640,
    )

    print("\nStarting INT8 static QDQ quantization...")

    quantize_static(
        model_input=str(input_model),
        model_output=str(output_model),
        calibration_data_reader=calibration_reader,

        quant_format=QuantFormat.QDQ,

        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,

        calibrate_method=CalibrationMethod.MinMax,

        per_channel=True,
        reduce_range=False,

        # Keep the final detection output-producing node in FP32.
        nodes_to_exclude=output_nodes_to_exclude,

        extra_options={
            "ActivationSymmetric": False,
            "WeightSymmetric": True,
        },
    )

    quantized_model = onnx.load(str(output_model))
    onnx.checker.check_model(quantized_model)

    fp32_size = input_model.stat().st_size / (1024 * 1024)
    int8_size = output_model.stat().st_size / (1024 * 1024)

    print("\nINT8 quantization completed successfully.")

    print(f"FP32 model size: {fp32_size:.2f} MB")
    print(f"INT8 model size: {int8_size:.2f} MB")

    print(
        f"Size reduction: "
        f"{(1 - int8_size / fp32_size) * 100:.2f}%"
    )

    print(f"Saved model: {output_model}")


if __name__ == "__main__":
    main()
