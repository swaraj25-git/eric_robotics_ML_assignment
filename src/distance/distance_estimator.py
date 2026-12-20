
"""
Monocular Distance Estimator
YOLO11n + Laptop Webcam

Distance is calculated using:
D = (Focal Length * Physical Object Height) / Pixel Height

Physical dimensions are for objects displayed on the smartphone,
not real-world traffic objects.
"""

# ==========================================
# CONFIGURATION
# ==========================================

# Physical height of the stop sign displayed on the phone.
OBJECT_HEIGHTS = {
    "stop_sign": 0.048,
      "cone":0.085,
        "barrier":0.045,  # metres (3.5 cm)
}

# ==========================================
# DISTANCE ESTIMATION
# ==========================================

def estimate_distance(class_name, bbox_height, focal_y):
    """
    Estimate camera-to-object distance.

    Args:
        class_name (str): YOLO detected class.
        bbox_height (float): Bounding box height in pixels.
        focal_y (float): Vertical focal length in pixels.

    Returns:
        float | None: Estimated distance in metres.
    """

    # Reject invalid bounding boxes
    if bbox_height is None or bbox_height <= 0:
        return None

    if focal_y is None or focal_y <= 0:
        return None

    # Only estimate objects with known physical dimensions
    if class_name not in OBJECT_HEIGHTS:
        return None

    physical_height = OBJECT_HEIGHTS[class_name]

    # Monocular pinhole camera equation
    distance = (
        focal_y * physical_height
    ) / float(bbox_height)

    if distance <= 0:
        return None

    return float(distance)


# ==========================================
# OPTIONAL: DISTANCE ERROR CALCULATION
# ==========================================

def calculate_distance_error(actual_distance, estimated_distance):
    """
    Calculate absolute and percentage distance error.
    """

    absolute_error = abs(
        actual_distance - estimated_distance
    )

    percentage_error = (
        absolute_error / actual_distance
    ) * 100 if actual_distance > 0 else None

    return absolute_error, percentage_error
