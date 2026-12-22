# ERIC Robotics – Machine Learning Assignment

**Candidate:** Swaraj Mangesh Mahale  
**Role:** Machine Learning Engineer  
**GitHub:** [swaraj25-git](https://github.com/swaraj25-git)
**Project Demo:** https://youtu.be/shkPUfidi3o

## 1. Project Overview

This project implements a vision-based object detection and distance estimation pipeline for robotics navigation.

The system detects three navigation-relevant object classes:

- Cone
- Barrier
- Stop Sign

<img width="1536" height="1024" alt="YOLO11n Optimization Results Dashboard" src="https://github.com/user-attachments/assets/b903ae12-8171-40be-8443-a9bc09a6a24c" />


A custom YOLO11n model is trained using a merged Roboflow dataset. The trained model is integrated with a calibrated camera pipeline to estimate the distance between the camera and detected objects.

The project also explores model optimization through ONNX conversion, FP16 precision and INT8 quantization. CPU and GPU inference performance are benchmarked to evaluate deployment suitability for edge robotics applications.

### Key Features

- Custom YOLO11n object detection.
- Three-class object detection.
- Camera intrinsic calibration using a checkerboard.
- Monocular, bounding-box-based distance estimation.
- Live object detection and distance annotation.
- FP32, FP16 and INT8 ONNX model variants.
- CPU and GPU inference benchmarking.
- Model accuracy, latency, FPS and storage comparison.

## 2. System Architecture

The overall pipeline consists of five stages:

1. Dataset preparation and merging.
2. YOLO11n model training.
3. Camera calibration and distance estimation.
4. ONNX conversion and model optimization.
5. CPU/GPU benchmarking and evaluation.

### Processing Pipeline

```text
          Camera Input
               |
               v
       Image Preprocessing
               |
               v
        YOLO11n Detector
               |
               v
       Object Classification
               |
               v
      Bounding Box Extraction
               |
               v
       Distance Estimation
               |
               v
    Detection + Distance Output
               |
               v
       Live Visualization
```

## 3. Dataset Preparation

The model was trained using datasets obtained from Roboflow Universe.

Four datasets were combined:

- Cone Dataset 1
- Cone Dataset 2
- Barrier Dataset
- Stop Sign Dataset

The datasets were merged into a unified YOLO-format dataset with three target classes.

### Dataset Distribution

| Split | Images |
|---|---:|
| Training | 4,061 |
| Validation | 609 |
| Testing | 189 |
| **Total** | **4,859** |

### Class Distribution

| Class | Object Instances |
|---|---:|
| Cone | 5,492 |
| Barrier | 1,018 |
| Stop Sign | 1,423 |

The merged dataset contains 4,859 unique images.

Class IDs:

```yaml
names:
  0: cone
  1: barrier
  2: stop_sign
```

Dataset merging and annotation processing are implemented in:

`src/data/merge_datasets.py`

The dataset itself is excluded from the Git repository because of its size and external source licensing.

## 4. Model Training

### Model

YOLO11n (Ultralytics)

The pretrained YOLO11n model was fine-tuned on the merged three-class dataset using transfer learning.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Model | YOLO11n |
| Epochs | 100 |
| Input image size | 640 × 640 |
| Training device | NVIDIA RTX 4050 Laptop GPU |
| Framework | Ultralytics |
| Dataset format | YOLO |

The best-performing checkpoint was saved as:

`runs/yolo11n_baseline/weights/best.pt`

### Test Set Evaluation — PyTorch

Evaluation was performed on the independent test split containing 189 images and 330 object instances.

| Metric | Result |
|---|---:|
| Precision | 88.56% |
| Recall | 87.44% |
| mAP@50 | 89.22% |
| mAP@50-95 | 56.03% |

### Per-Class Performance

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| Cone | 93.0% | 83.1% | 89.2% | 59.1% |
| Barrier | 76.6% | 81.1% | 81.8% | 49.8% |
| Stop Sign | 96.1% | 98.1% | 96.6% | 59.2% |

## 5. Camera Calibration

Camera calibration was performed using a checkerboard pattern to estimate the intrinsic camera parameters and lens distortion coefficients.

### Calibration Configuration

| Parameter | Value |
|---|---:|
| Camera resolution | 1280 × 720 |
| Checkerboard internal corners | 10 × 7 |
| Checkerboard square size | 24 mm |
| Calibration images | 31 |
| Valid calibration images | 31 |
| RMS calibration error | 0.9949 px |
| Mean reprojection error | 0.8060 px |

### Camera Intrinsic Matrix

```text
[[989.1557,   0.0000, 622.0242],
 [  0.0000, 987.2728, 346.0736],
 [  0.0000,   0.0000,   1.0000]]
```

The calibration parameters are stored in:

`results/camera_calibration/camera_params.npz`

Calibration implementation:

`src/distance/calibrate_camera.py`

## 6. Distance Estimation

The system uses monocular camera geometry and known physical object dimensions to estimate the distance to detected objects.

The bounding-box height is extracted from the YOLO detection output.

The estimated distance is calculated using:

\[
D = \frac{f_y \times H}{h}
\]

Where:

- \(D\) = estimated distance from the camera.
- \(f_y\) = vertical focal length in pixels.
- \(H\) = known physical object height.
- \(h\) = detected bounding-box height in pixels.

The focal length is obtained from camera calibration.

Class-specific physical dimensions are configured in the distance estimation implementation.

The distance estimation pipeline supports:

- Cone
- Barrier
- Stop Sign

The live application displays the detected class, confidence, bounding box and estimated distance.

Implementation:

`src/distance/distance_estimator.py`

Live inference:

`src/distance/live_distance.py`

### Distance Estimation Assumptions

- The physical dimensions configured for each class should represent the actual objects being detected.
- The object should be sufficiently visible for reliable bounding-box extraction.
- The estimated distance is camera-relative, not a complete 3D world-coordinate measurement.
- Detection-box inaccuracies, object orientation, occlusion and camera calibration errors can affect distance estimates.

## 7. Model Optimization

The trained PyTorch model was exported to ONNX and evaluated using three precision configurations.

### FP32 ONNX

The original ONNX model was exported from the trained YOLO11n checkpoint.

Model:

`best_fp32.onnx`

### FP16 Optimization

The model was exported using half-precision floating-point weights and operations.

Model:

`best_fp16.onnx`

### INT8 Quantization

Static INT8 quantization was performed using ONNX Runtime's QDQ quantization format.

Configuration:

| Parameter | Configuration |
|---|---|
| Quantization method | Static |
| Quantization format | QDQ |
| Weight type | INT8 |
| Activation type | UINT8 |
| Calibration method | MinMax |
| Calibration images | 300 |
| Weight quantization | Per-channel |
| Detection output | Final output-producing node excluded from quantization |

The final INT8 model was saved as:

`best_int8_fp32_output.onnx`

The final detection output is retained in FP32 to avoid excessive loss of detection confidence caused by quantizing the output tensor.

### Model Size Comparison

| Model | Size | Reduction vs FP32 |
|---|---:|---:|
| FP32 | 10.17 MB | — |
| FP16 | 5.14 MB | 49.46% |
| INT8 | 3.06 MB | 69.91% |

## 8. ONNX Model Accuracy Evaluation

The FP32, FP16 and INT8 ONNX models were evaluated on the same 189-image test split.

### Validation Results

| Metric | FP32 ONNX | FP16 ONNX | INT8 ONNX |
|---|---:|---:|---:|
| Precision | 89.4% | 89.4% | 88.2% |
| Recall | 86.6% | 86.6% | 85.0% |
| mAP@50 | 88.5% | 88.5% | 88.1% |
| mAP@50-95 | 55.2% | 55.1% | 52.8% |

The INT8 model retains a similar mAP@50 to the FP32 ONNX model, with a reduction in mAP@50-95.

This indicates that the quantized model retains much of the detection capability while substantially reducing model storage requirements.

## 9. Performance Benchmarking

Benchmarking was conducted using ONNX Runtime on:

- CPUExecutionProvider
- CUDAExecutionProvider (NVIDIA RTX 4050 Laptop GPU)

### Benchmark Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Input resolution | 640 × 640 |
| Test images | 189 |
| Warm-up images | 10 |
| Benchmark rounds | 3 |
| Total measured inferences per configuration | 567 |
| Runtime | ONNX Runtime |
| GPU | NVIDIA RTX 4050 Laptop GPU |

The benchmark measures ONNX Runtime model execution using preprocessed image tensors. Image loading, preprocessing, NMS and distance estimation are excluded from the measured inference latency.

### CPU Benchmark

| Model | Average Latency | P95 Latency | FPS |
|---|---:|---:|---:|
| FP32 | 152.094 ms | 573.323 ms | 6.57 |
| FP16 | 40.153 ms | 50.136 ms | 24.90 |
| INT8 | 34.415 ms | 43.233 ms | 29.06 |

### GPU Benchmark — RTX 4050

| Model | Average Latency | P95 Latency | FPS |
|---|---:|---:|---:|
| FP32 | 7.533 ms | 11.049 ms | 132.75 |
| FP16 | 7.174 ms | 10.261 ms | 139.39 |
| INT8 | 21.839 ms | 27.536 ms | 45.79 |

### Benchmark Observations

**CPU:**

- INT8 achieved the highest measured throughput at 29.06 FPS.
- INT8 achieved approximately 4.42× the throughput of FP32.
- FP16 achieved approximately 3.79× the throughput of FP32.

**GPU:**

- FP16 achieved the highest measured throughput at 139.39 FPS.
- FP16 was approximately 4.99% faster than FP32.
- INT8 was slower than both FP32 and FP16 on the RTX 4050.

The INT8 GPU result is affected by execution-provider placement and data-transfer overhead. ONNX Runtime reported additional Memcpy nodes and operations not assigned to the preferred execution provider.

Consequently, lower numerical precision did not translate into better GPU throughput in this configuration.

### Optimization Conclusion

- FP32 provides the baseline reference model.
- FP16 provides the best measured GPU throughput with substantially reduced model size.
- INT8 provides the smallest model and best measured CPU throughput.

The deployment precision should therefore be selected according to the available hardware and performance requirements.

## 10. Project Structure

```text
eric_robotics_assignment/
│
├── datasets/
│   └── merged/
│       ├── train/
│       ├── valid/
│       ├── test/
│       └── data.yaml
│
├── runs/
│   └── yolo11n_baseline/
│       └── weights/
│           ├── best.pt
│           ├── best_fp32.onnx
│           ├── best_fp16.onnx
│           └── best_int8_fp32_output.onnx
│
├── src/
│   ├── data/
│   │   └── merge_datasets.py
│   │
│   ├── detection/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   │
│   ├── distance/
│   │   ├── calibrate_camera.py
│   │   ├── distance_estimator.py
│   │   ├── inspect_calibration.py
│   │   ├── validate_calibration.py
│   │   └── live_distance.py
│   │
│   └── optimization/
│       ├── benchmark.py
│       ├── onnx_benchmark.py
│       ├── analyze_quantized_graph.py
│       ├── inspect_int8.py
│       └── quantize_int8.py
│
├── results/
│   ├── camera_calibration/
│   ├── evaluation/
│   └── optimization/
│
├── ml_edge.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## 11. Installation and Execution

### Environment Setup

Create and activate a Python virtual environment:

```powershell
python -m venv ml_env
.\ml_env\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
pip install -r requirements.txt
```

### Model Training

```powershell
python src/detection/train.py
```

### Model Evaluation

```powershell
python src/detection/evaluate.py
```

### Camera Calibration

```powershell
python src/distance/calibrate_camera.py
```

### Live Detection and Distance Estimation

```powershell
python src/distance/live_distance.py
```

### INT8 Quantization

```powershell
python src/optimization/quantize_int8.py --num-calib 300
```

### ONNX Benchmarking

```powershell
python src/optimization/onnx_benchmark.py
```

Note: Dataset files, calibration images and trained model weights must be available locally before executing the corresponding scripts.

## 12. Limitations and Future Improvements

Potential improvements include:

- Testing INT8 quantization with different calibration strategies.
- Investigating CUDA execution-provider support for quantized operations.
- Evaluating TensorRT deployment for NVIDIA edge hardware.
- Improving monocular distance estimation using more representative physical dimensions and additional calibration data.
- Evaluating robustness under varying lighting, weather and object orientations.
- Testing deployment on dedicated edge-computing hardware.
- Measuring complete end-to-end pipeline latency, including preprocessing, postprocessing and distance estimation.

## 13. Conclusion

This project demonstrates an end-to-end machine learning pipeline for robotics-oriented object detection and distance estimation.

A custom YOLO11n model was trained to detect cones, barriers and stop signs. Camera calibration and monocular geometry were integrated to estimate object distances.

The model was exported to ONNX and evaluated using FP32, FP16 and INT8 configurations.

The experiments demonstrate that model optimization involves balancing detection accuracy, storage requirements and hardware-specific inference performance.

FP16 provided the best measured GPU throughput, while INT8 delivered the smallest model and highest measured CPU throughput.

The resulting implementation provides a foundation for deploying vision-based perception systems in robotics applications.


## 13. Contact

**Swaraj Mangesh Mahale**  
Robotics and Automation Engineering

- GitHub: [swaraj25-git](https://github.com/swaraj25-git)
- Phone: +91 7057498475
- Email: swarajmahale25@gmail.com

---

*Developed as part of the Machine Learning Engineer technical assignment for ERIC Robotics.*
