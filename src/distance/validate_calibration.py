
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PARAM_FILE = (
    ROOT / "results" /
    "camera_calibration" / "camera_params.npz"
)

data = np.load(PARAM_FILE)

camera_matrix = data["camera_matrix"]
dist_coeffs = data["dist_coeffs"]

WIDTH = int(data["image_width"])
HEIGHT = int(data["image_height"])

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix,
    dist_coeffs,
    (WIDTH, HEIGHT),
    1,
    (WIDTH, HEIGHT)
)

map_x, map_y = cv2.initUndistortRectifyMap(
    camera_matrix,
    dist_coeffs,
    None,
    new_camera_matrix,
    (WIDTH, HEIGHT),
    cv2.CV_32FC1
)

print("Calibration loaded successfully.")
print("Press Q to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
        frame = cv2.resize(frame, (WIDTH, HEIGHT))

    undistorted = cv2.remap(
        frame,
        map_x,
        map_y,
        cv2.INTER_LINEAR
    )

    # comparison = np.hstack((
    #     frame,
    #     undistorted
    # ))

    # Resize both images to fit laptop screen
    display_width = 640
    display_height = 360

    original_small = cv2.resize(
        frame,
        (display_width, display_height)
    )

    undistorted_small = cv2.resize(
        undistorted,
        (display_width, display_height)
    )

    comparison = np.hstack((
        original_small,
        undistorted_small
    ))

    cv2.namedWindow(
        "Camera Calibration Validation",
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        "Camera Calibration Validation",
        1280,
        400
    )

    cv2.putText(
        comparison,
        "ORIGINAL",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        comparison,
        "UNDISTORTED",
        (WIDTH + 20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Camera Calibration Validation", comparison)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
