
import cv2
import numpy as np
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

CALIB_DIR = ROOT / "results" / "camera_calibration"
IMAGE_DIR = CALIB_DIR / "images"

OUTPUT_FILE = CALIB_DIR / "camera_params.npz"

# Physical checkerboard:
# 10 x 7 squares = 9 x 6 internal corners

CHECKERBOARD = (9, 6)

# You previously specified 2.4 cm per square.
# Use 24.0 only if the physical square measures 24 mm.
# If the actual printed square measures 25 mm, change this to 25.0.

SQUARE_SIZE_MM = 24.0

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

MIN_IMAGES = 15

# Subpixel refinement criteria
CRITERIA = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    50,
    0.001
)

# ==========================================
# SETUP
# ==========================================

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
CALIB_DIR.mkdir(parents=True, exist_ok=True)

# Generate checkerboard 3D object points

objp = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

objp *= SQUARE_SIZE_MM

object_points = []
image_points = []

# Store only images captured in this session
captured_files = []

image_size = None

# ==========================================
# CHECKERBOARD DETECTION FUNCTION
# ==========================================

def detect_checkerboard(gray):

    # Prefer the more robust SB detector

    if hasattr(cv2, "findChessboardCornersSB"):

        found, corners = cv2.findChessboardCornersSB(
            gray,
            CHECKERBOARD,
            flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        # SB already performs refined corner detection
        return found, corners

    # Fallback to standard detector

    found, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        flags=(
            cv2.CALIB_CB_ADAPTIVE_THRESH |
            cv2.CALIB_CB_NORMALIZE_IMAGE
        )
    )

    if found:

        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            CRITERIA
        )

    return found, corners


# ==========================================
# START CAMERA
# ==========================================

camera = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    FRAME_WIDTH
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    FRAME_HEIGHT
)

if not camera.isOpened():
    raise RuntimeError(
        "Could not open laptop webcam. "
        "Check camera index and permissions."
    )

actual_width = int(
    camera.get(cv2.CAP_PROP_FRAME_WIDTH)
)

actual_height = int(
    camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

print("=" * 55)
print("CAMERA CALIBRATION")
print("=" * 55)

print(f"Camera resolution: {actual_width} x {actual_height}")
print(f"Checkerboard: {CHECKERBOARD[0]} x {CHECKERBOARD[1]} internal corners")
print(f"Square size: {SQUARE_SIZE_MM} mm")

print("\nCONTROLS:")
print("SPACE : Capture checkerboard")
print("Q     : Finish and calibrate")
print("ESC   : Exit")

print("\nMove checkerboard to different positions.")
print("=" * 55)

# ==========================================
# CAPTURE IMAGES
# ==========================================

image_count = 0

try:

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Camera frame unavailable.")
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Detect checkerboard in current frame

        found, corners = detect_checkerboard(gray)

        display = frame.copy()

        if found:

            cv2.drawChessboardCorners(
                display,
                CHECKERBOARD,
                corners,
                found
            )

            status = "CHECKERBOARD DETECTED - PRESS SPACE"
            status_color = (0, 255, 0)

        else:

            status = "Searching for checkerboard..."
            status_color = (0, 0, 255)

        # Display capture information

        cv2.putText(
            display,
            f"Images captured: {image_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            status,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2
        )

        cv2.putText(
            display,
            "SPACE: Capture | Q: Calibrate | ESC: Exit",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1
        )

        cv2.imshow(
            "Camera Calibration",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        # Finish capture

        if key == ord("q"):
            print("\nFinishing image capture...")
            break

        # Exit without calibration

        elif key == 27:
            print("\nCalibration cancelled.")
            image_count = 0
            break

        # Capture valid checkerboard

        elif key == ord(" ") and found:

            filename = IMAGE_DIR / (
                f"calib_session_{image_count:03d}.jpg"
            )

            saved = cv2.imwrite(
                str(filename),
                frame
            )

            if saved:

                captured_files.append(filename)
                image_count += 1

                print("Captured:", filename.name)

            else:

                print("Failed to save image.")

        elif key == ord(" ") and not found:

            print(
                "Cannot capture: "
                "checkerboard not detected."
            )

finally:

    camera.release()
    cv2.destroyAllWindows()

# ==========================================
# CHECK CAPTURED IMAGES
# ==========================================

print("\n" + "=" * 55)
print("CALIBRATION IMAGE PROCESSING")
print("=" * 55)

print("Images captured:", image_count)

if image_count < MIN_IMAGES:

    raise RuntimeError(
        f"Need at least {MIN_IMAGES} valid captures. "
        f"Currently captured: {image_count}"
    )

# ==========================================
# PROCESS CALIBRATION IMAGES
# ==========================================

for image_file in captured_files:

    image = cv2.imread(
        str(image_file)
    )

    if image is None:

        print("[FAILED TO READ]", image_file.name)
        continue

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    current_size = (
        gray.shape[1],
        gray.shape[0]
    )

    if image_size is None:

        image_size = current_size

    elif current_size != image_size:

        print("[SKIPPED RESOLUTION]", image_file.name)
        continue

    found, corners = detect_checkerboard(gray)

    if found:

        object_points.append(
            objp.copy()
        )

        image_points.append(
            corners
        )

        print("[VALID]", image_file.name)

    else:

        print("[REJECTED]", image_file.name)

print("\nValid images:", len(object_points))
print("Rejected images:", image_count - len(object_points))

if len(object_points) < MIN_IMAGES:

    raise RuntimeError(
        "Insufficient valid calibration images. "
        "Capture additional checkerboard views."
    )

# ==========================================
# CAMERA CALIBRATION
# ==========================================

print("\nCalculating camera parameters...")

rms, camera_matrix, dist_coeffs, rvecs, tvecs = (
    cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None
    )
)

# ==========================================
# REPROJECTION ERROR
# ==========================================

total_error = 0.0
per_image_errors = []

for i in range(len(object_points)):

    projected_points, _ = cv2.projectPoints(
        object_points[i],
        rvecs[i],
        tvecs[i],
        camera_matrix,
        dist_coeffs
    )

    observed = np.asarray(
    image_points[i],
        dtype=np.float64
    ).reshape(-1, 2)

    projected = np.asarray(
        projected_points,
        dtype=np.float64
    ).reshape(-1, 2)

    error = np.linalg.norm(
        observed - projected,
        axis=1
    ).mean()

    # error = cv2.norm(
    #     image_points[i],
    #     projected_points,
    #     cv2.NORM_L2
    # ) / len(projected_points)

    per_image_errors.append(error)
    total_error += error

mean_error = total_error / len(object_points)

# ==========================================
# CAMERA PARAMETERS
# ==========================================

fx = camera_matrix[0, 0]
fy = camera_matrix[1, 1]

cx = camera_matrix[0, 2]
cy = camera_matrix[1, 2]

# ==========================================
# SAVE PARAMETERS
# ==========================================

np.savez(
    OUTPUT_FILE,

    camera_matrix=camera_matrix,
    dist_coeffs=dist_coeffs,

    # Compatibility with common alternative naming
    mtx=camera_matrix,
    dist=dist_coeffs,

    image_width=image_size[0],
    image_height=image_size[1],

    rms=rms,
    mean_reprojection_error=mean_error,

    square_size_mm=SQUARE_SIZE_MM,

    checkerboard=np.array(CHECKERBOARD)
)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 55)
print("CAMERA CALIBRATION COMPLETED")
print("=" * 55)

print("\nCamera Matrix:")
print(camera_matrix)

print("\nDistortion Coefficients:")
print(dist_coeffs)

print("\nFocal Length X:", fx)
print("Focal Length Y:", fy)

print("\nPrincipal Point:")
print(f"CX: {cx:.3f}")
print(f"CY: {cy:.3f}")

print("\nImage Resolution:")
print(f"{image_size[0]} x {image_size[1]}")

print("\nRMS Calibration Error:", rms)

print("Mean Reprojection Error:", mean_error)

print("\nIndividual Image Errors:")

for i, error in enumerate(per_image_errors):

    print(
        f"Image {i + 1}: {error:.4f} pixels"
    )

print("\nSaved calibration:", OUTPUT_FILE)

# ==========================================
# QUALITY CHECK
# ==========================================

print("\nCALIBRATION QUALITY:")

if mean_error < 0.5:

    print("Excellent calibration.")

elif mean_error < 1.0:

    print("Good calibration.")

elif mean_error < 2.0:

    print("Moderate calibration. Consider recapturing.")

else:

    print("Poor calibration. Check board flatness and image quality.")

print("\n" + "=" * 55)
print("CALIBRATION FINISHED")
print("=" * 55)
