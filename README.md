# ERIC Robotics – Machine Learning Assignment

**Candidate:** Swaraj Mangesh Mahale  
**Role:** Machine Learning Engineer  
**GitHub:** [swaraj25-git](https://github.com/swaraj25-git)
***Project Demo*** https://youtu.be/shkPUfidi3o

## 1. Project Overview

This project implements a computer vision pipeline for detecting traffic-related objects and estimating their distance from a monocular camera.

The system uses a YOLO11n object detection model trained to identify three object categories:

- Cone
- Barrier
- Stop Sign

The project also includes camera calibration using a checkerboard pattern and monocular distance estimation using the pinhole camera model.

## 2. Objectives

- Prepare and combine multiple object detection datasets.
- Train a YOLO11n model for traffic object detection.
- Evaluate the trained model using an independent test dataset.
- Calibrate the camera using checkerboard images.
- Estimate object distance using camera parameters and bounding-box dimensions.
- Perform real-time object detection and distance estimation using a webcam.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Object Detection | Ultralytics YOLO11n |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Dataset Format | YOLO |
| Numerical Processing | NumPy |
| Camera | Laptop Webcam |
| Development Environment | VS Code |
| Hardware Acceleration | NVIDIA GPU (CUDA) |

## 4. Project Structure

```text
eric_robotics_assignment/
│
├── datasets/
│   └── merged/                  # Merged YOLO dataset (not tracked)
│
├── src/
│   ├── data/
│   │   └── merge_datasets.py    # Dataset merging and preparation
│   │
│   ├── detection/
│   │   ├── train.py             # Model training
│   │   ├── evaluate.py          # Test-set evaluation
│   │   └── predict.py           # Object detection inference
│   │
│   └── distance/
│       ├── calibrate_camera.py  # Camera calibration
│       ├── validate_calibration.py
│       ├── inspect_calibration.py
│       ├── distance_estimator.py
│       └── live_distance.py     # Live detection and distance estimation
│
├── results/
│   ├── camera_calibration/
│   │   └── camera_params.npz
│   │
│   └── evaluation/
│       ├── test_metrics.json
│       └── yolo11n_test/
│
├── runs/
│   └── yolo11n_baseline/        # Training artifacts (model weights)
│
├── ml_edge.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** Large datasets, virtual environments, raw calibration captures, and temporary outputs are excluded from version control.

## 5. Dataset Preparation

Four Roboflow Universe dataset subsets were used:

- Cone Dataset 1
- Cone Dataset 2
- Barrier Dataset
- Stop Sign Dataset

The datasets were combined into a unified YOLO-format dataset with three classes.

| Class ID | Class Name |
|---|---|
| 0 | cone |
| 1 | barrier |
| 2 | stop_sign |

### Merged Dataset Distribution

| Split | Images |
|---|---:|
| Training | 4,061 |
| Validation | 609 |
| Testing | 189 |
| **Total** | **4,859** |

The dataset merging script handles class mapping and annotation preparation.

Run:

```bash
python src/data/merge_datasets.py
```

The merged dataset configuration is stored in `datasets/merged/data.yaml`.

## 6. Model Training

The project uses **YOLO11n (Nano)**, selected for its lightweight architecture and suitability for real-time inference.

Training configuration:

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Epochs | 100 |
| Dataset | Custom merged YOLO dataset |
| Classes | 3 |
| Framework | Ultralytics |
| Hardware | NVIDIA RTX 4050 Laptop GPU |

Run training:

```bash
python src/detection/train.py
```

The trained model weights are saved under:

```text
runs/yolo11n_baseline/weights/
```

The best-performing checkpoint is `best.pt`.

## 7. Model Evaluation

The trained model was evaluated on the independent test split.

### Overall Test Results

| Metric | Result |
|---|---:|
| Precision | 88.56% |
| Recall | 87.44% |
| mAP@50 | 89.22% |
| mAP@50–95 | 56.03% |

### Class-wise Results

| Class | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Cone | 93.0% | 83.1% | 89.2% | 59.1% |
| Barrier | 76.6% | 81.1% | 81.8% | 49.8% |
| Stop Sign | 96.1% | 98.1% | 96.6% | 59.2% |

Evaluation results and plots are available in:

```text
results/evaluation/
```

Run evaluation:

```bash
python src/detection/evaluate.py
```

## 8. Camera Calibration

Camera calibration was performed using a checkerboard pattern and OpenCV.

### Calibration Setup

| Parameter | Value |
|---|---|
| Camera Resolution | 1280 × 720 |
| Checkerboard Inner Corners | 10 × 7 |
| Square Size | 24 mm |
| Calibration Images | 31 |
| Valid Calibration Images | 31 |

### Camera Matrix

```text
[[989.15573919   0.         622.02423796]
 [  0.         987.27282222 346.07356012]
 [  0.           0.           1.        ]]
```

### Calibration Results

| Parameter | Result |
|---|---:|
| Focal Length X | 989.16 px |
| Focal Length Y | 987.27 px |
| Principal Point X | 622.02 px |
| Principal Point Y | 346.07 px |
| RMS Calibration Error | 0.995 px |
| Mean Reprojection Error | 0.806 px |

The calibration parameters are saved in:

```text
results/camera_calibration/camera_params.npz
```

## 9. Monocular Distance Estimation

Object distance is estimated using the pinhole camera model.

The implementation uses the detected bounding-box height and the known physical height of the object.

### Distance Estimation Formula

\[
D = \frac{f_y \times H}{h}
\]

Where:

- \(D\) = Estimated distance from camera
- \(f_y\) = Vertical focal length in pixels
- \(H\) = Actual physical object height
- \(h\) = Detected bounding-box height in pixels

The system uses camera calibration parameters to improve distance estimation.

### Implementation

The distance estimation logic is implemented in:

```text
src/distance/distance_estimator.py
```

For live webcam inference:

```bash
python src/distance/live_distance.py
```

The live pipeline displays detected object classes, confidence scores, bounding boxes, and estimated distance where the required physical dimensions are configured.

**Note:** Distance estimation depends on accurate physical object dimensions and reliable bounding-box localization. Class-specific physical dimensions must be calibrated before treating distance estimates as generally accurate.

## 10. Installation and Setup

### Prerequisites

- Python 3.x
- NVIDIA GPU with compatible CUDA-enabled PyTorch, if using GPU acceleration
- Webcam
- Git

### Clone the Repository

```bash
git clone https://github.com/swaraj25-git/eric_robotics_ML_assignment.git

cd eric_robotics_ML_assignment
```

### Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv ml_env

.\ml_env\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

Ensure that the installed PyTorch and torchvision builds are compatible with each other and with your CUDA environment.

## 11. Running the Project

Execute the scripts from the repository root.

| Task | Command |
|---|---|
| Merge datasets | `python src/data/merge_datasets.py` |
| Train model | `python src/detection/train.py` |
| Evaluate model | `python src/detection/evaluate.py` |
| Run prediction | `python src/detection/predict.py` |
| Calibrate camera | `python src/distance/calibrate_camera.py` |
| Validate calibration | `python src/distance/validate_calibration.py` |
| Live distance estimation | `python src/distance/live_distance.py` |

**Important:** The dataset must be downloaded and prepared before training. The model checkpoint and calibration file must be available before running their respective inference and distance-estimation scripts.

## 12. Current Limitations and Future Improvements

Potential improvements include:

- Improving barrier detection and localization.
- Expanding distance validation across different object sizes and camera distances.
- Reducing inference latency for real-time deployment.
- Evaluating model export formats such as ONNX.
- Benchmarking GPU and CPU inference performance.
- Testing under different lighting conditions and camera angles.

## 13. Contact

**Swaraj Mangesh Mahale**  
Robotics and Automation Engineering

- GitHub: [swaraj25-git](https://github.com/swaraj25-git)
- Phone: +91 7057498475
- Email: swarajmahale25@gmail.com

---

*Developed as part of the Machine Learning Engineer technical assignment for ERIC Robotics.*
