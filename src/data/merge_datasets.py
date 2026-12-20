
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import shutil
import yaml
import cv2
import math

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "merged"

SOURCE_DATASETS = {
    "cone_1": {
        "path": RAW_DIR / "cone_1",
        "class_mapping": {4: 0}
    },

    "cone_2": {
        "path": RAW_DIR / "cone_2",
        "class_mapping": {0: 0}
    },

    "barrier": {
        "path": RAW_DIR / "barrier",
        "class_mapping": {0: 1}
    },

    "stop_sign": {
        "path": RAW_DIR / "stop_sign",
        "class_mapping": {
            0: 2,
            1: 2,
            2: 2,
            3: 2
        }
    }
}

FINAL_CLASSES = {
    0: "cone",
    1: "barrier",
    2: "stop_sign"
}

SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

# If an identical image appears in multiple splits,
# assign it to the later split in this priority.
# This ensures it cannot appear in multiple splits.
SPLIT_PRIORITY = {
    "train": 0,
    "valid": 1,
    "test": 2
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def sha256_file(path):

    hasher = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


def read_mapped_labels(label_file, mapping, dataset_name):

    mapped = []

    for line_number, line in enumerate(
        label_file.read_text(
            encoding="utf-8-sig"
        ).splitlines(),
        start=1
    ):

        values = line.strip().split()

        if not values:
            continue

        try:
            old_id = int(values[0])
            coords = list(map(float, values[1:]))

        except ValueError:
            raise ValueError(
                f"Invalid annotation values: "
                f"{label_file}, line {line_number}"
            )

        # Ignore classes not selected for this project.
        if old_id not in mapping:
            continue

        if not all(math.isfinite(v) for v in coords):
            raise ValueError(
                f"Non-finite coordinates: {label_file}"
            )

        # ------------------------------------------------
        # FORMAT 1: YOLO OBJECT DETECTION
        # class_id xc yc width height
        # ------------------------------------------------

        if len(coords) == 4:

            xc, yc, bw, bh = coords

            if bw <= 0 or bh <= 0:
                raise ValueError(
                    f"Invalid bbox dimensions: {label_file}"
                )

            x1 = xc - bw / 2
            y1 = yc - bh / 2
            x2 = xc + bw / 2
            y2 = yc + bh / 2

        # ------------------------------------------------
        # FORMAT 2: YOLO SEGMENTATION
        # class_id x1 y1 x2 y2 x3 y3 ...
        # Convert polygon into a bounding rectangle.
        # ------------------------------------------------

        elif len(coords) >= 6 and len(coords) % 2 == 0:

            polygon_x = coords[0::2]
            polygon_y = coords[1::2]

            if not all(
                0 <= v <= 1
                for v in coords
            ):
                raise ValueError(
                    f"Invalid normalized polygon: {label_file}"
                )

            x1 = min(polygon_x)
            y1 = min(polygon_y)
            x2 = max(polygon_x)
            y2 = max(polygon_y)

        else:

            raise ValueError(
                f"Unsupported annotation format in "
                f"{label_file}, line {line_number}: "
                f"{len(values)} values"
            )

        # ------------------------------------------------
        # CLIP BOUNDING BOX TO IMAGE BOUNDARIES
        # ------------------------------------------------

        if x2 <= 0 or y2 <= 0 or x1 >= 1 or y1 >= 1:

            raise ValueError(
                f"Bbox completely outside image: {label_file}"
            )

        original = (x1, y1, x2, y2)

        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))

        if x2 <= x1 or y2 <= y1:

            raise ValueError(
                f"Degenerate bbox after clipping: {label_file}"
            )

        if original != (x1, y1, x2, y2):
            clipping_counts[dataset_name] += 1

        # ------------------------------------------------
        # CONVERT TO YOLO CENTER FORMAT
        # ------------------------------------------------

        new_xc = (x1 + x2) / 2
        new_yc = (y1 + y2) / 2

        new_bw = x2 - x1
        new_bh = y2 - y1

        new_id = mapping[old_id]

        mapped.append((
            new_id,
            new_xc,
            new_yc,
            new_bw,
            new_bh
        ))

    return mapped

def build_image_index(image_dir):

    image_index = {}

    for image_path in image_dir.iterdir():

        if image_path.suffix.lower() in IMAGE_EXTENSIONS:

            image_index[image_path.stem] = image_path

    return image_index


# ============================================================
# INITIALIZE
# ============================================================

if not RAW_DIR.exists():
    raise FileNotFoundError(
        f"Raw dataset directory not found: {RAW_DIR}"
    )

records = {}

missing_pairs = []
discarded_annotations = Counter()
clipping_counts = Counter()
duplicate_images = 0

print("=" * 60)
print("STARTING DATASET MERGING")
print("=" * 60)

# ============================================================
# PROCESS SOURCE DATASETS
# ============================================================

for dataset_name, config in SOURCE_DATASETS.items():

    root = config["path"]
    mapping = config["class_mapping"]

    if not root.exists():
        raise FileNotFoundError(
            f"Dataset not found: {root}"
        )

    print(f"\nProcessing: {dataset_name}")

    for split in SPLITS:

        image_dir = root / split / "images"
        label_dir = root / split / "labels"

        if not image_dir.exists() or not label_dir.exists():

            raise FileNotFoundError(
                f"Missing folders: {dataset_name}/{split}"
            )

        image_index = build_image_index(image_dir)

        label_files = sorted(label_dir.glob("*.txt"))

        for label_file in label_files:

            image_path = image_index.get(label_file.stem)

            if image_path is None:

                missing_pairs.append(str(label_file))
                continue

            mapped_labels = read_mapped_labels(
                label_file,
                mapping,
                dataset_name
            )

            if not mapped_labels:

                discarded_annotations[dataset_name] += 1
                continue

            # Validate image readability.
            image = cv2.imread(str(image_path))

            if image is None:

                raise ValueError(
                    f"Unreadable image: {image_path}"
                )

            digest = sha256_file(image_path)

            if digest not in records:

                records[digest] = {
                    "image": image_path,
                    "split": split,
                    "labels": set(),
                    "sources": set()
                }

            else:

                duplicate_images += 1

                current_split = records[digest]["split"]

                # Prevent the same image appearing across splits.
                if (
                    SPLIT_PRIORITY[split] >
                    SPLIT_PRIORITY[current_split]
                ):

                    records[digest]["image"] = image_path
                    records[digest]["split"] = split

            records[digest]["labels"].update(mapped_labels)
            records[digest]["sources"].add(dataset_name)

        print(
            f"  {split}: "
            f"{len(label_files)} annotation files processed"
        )


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

if OUTPUT_DIR.exists():

    print("\nRemoving previous merged dataset...")

    shutil.rmtree(OUTPUT_DIR)

for split in SPLITS:

    (OUTPUT_DIR / split / "images").mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT_DIR / split / "labels").mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# WRITE MERGED DATASET
# ============================================================

split_counts = Counter()
object_counts = Counter()

for digest, record in records.items():

    image_path = record["image"]
    split = record["split"]

    output_name = (
        digest[:16] +
        image_path.suffix.lower()
    )

    destination_image = (
        OUTPUT_DIR / split / "images" / output_name
    )

    destination_label = (
        OUTPUT_DIR / split / "labels" /
        f"{Path(output_name).stem}.txt"
    )

    shutil.copy2(
        image_path,
        destination_image
    )

    sorted_labels = sorted(record["labels"])

    with open(
        destination_label,
        "w",
        encoding="utf-8"
    ) as file:

        for label in sorted_labels:

            class_id = label[0]

            file.write(
                f"{class_id} " +
                " ".join(
                    f"{v:.6f}" for v in label[1:]
                ) +
                "\n"
            )

            object_counts[class_id] += 1

    split_counts[split] += 1


# ============================================================
# GENERATE DATA.YAML
# ============================================================

data_config = {
    "path": OUTPUT_DIR.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 3,
    "names": FINAL_CLASSES
}

with open(
    OUTPUT_DIR / "data.yaml",
    "w",
    encoding="utf-8"
) as file:

    yaml.safe_dump(
        data_config,
        file,
        sort_keys=False
    )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("DATASET MERGING COMPLETED")
print("=" * 60)

print("\nUnique images:", len(records))

print("\nSPLIT COUNTS:")

for split in SPLITS:

    print(
        f"{split}: {split_counts[split]}"
    )

print("\nOBJECT COUNTS:")

for class_id, class_name in FINAL_CLASSES.items():

    print(
        f"{class_name}: {object_counts[class_id]}"
    )

print("\nDUPLICATE IMAGE OCCURRENCES:", duplicate_images)

print("\nBOUNDING BOXES CLIPPED:")

for name, count in clipping_counts.items():

    print(f"{name}: {count}")

print("\nEMPTY MAPPED ANNOTATIONS:")

for name, count in discarded_annotations.items():

    print(f"{name}: {count}")

print("\nMISSING IMAGE-LABEL PAIRS:", len(missing_pairs))

print("\nOUTPUT DIRECTORY:", OUTPUT_DIR)
print("DATA YAML:", OUTPUT_DIR / "data.yaml")

print("\nDataset merging finished successfully.")
