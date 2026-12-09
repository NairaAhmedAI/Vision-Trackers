"""
MOT17 Dataset Preprocessing
---------------------------
Python-script version of the preprocessing workflow in
notebooks/advanced_machine_project.ipynb.

What it does:
1. Downloads MOT17 from Hugging Face if it is not already available.
2. Explores the dataset and checks sequence integrity.
3. Visualizes a sample frame and its Ground Truth boxes.
4. Filters pedestrian annotations (class == 1 and confidence == 1).
5. Calculates sequence-level statistics.
6. Converts FRCNN sequence annotations to YOLO detection labels.
7. Validates the generated YOLO labels.
8. Saves statistics and visualizations locally.

Run from the repository root:
    python src/preprocessing/mot17_preprocessing.py

Optional:
    python src/preprocessing/mot17_preprocessing.py --show-plots
    python src/preprocessing/mot17_preprocessing.py --skip-download
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import matplotlib

# Use a non-interactive backend by default so the script also works in terminals.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
from huggingface_hub import snapshot_download


# ---------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "MOT17"
TRAIN_DIR = RAW_DATA_DIR / "train"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "MOT17_YOLO"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "preprocessing"

HF_REPO_ID = "Drunk-guardian/MOT17"

GT_COLUMNS = [
    "frame",
    "id",
    "bb_left",
    "bb_top",
    "bb_width",
    "bb_height",
    "confidence",
    "class",
    "visibility",
]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------
# 1. Dataset loading
# ---------------------------------------------------------------------

def download_dataset(skip_download: bool = False) -> None:
    """Download MOT17 from Hugging Face when the local dataset is missing."""
    if TRAIN_DIR.exists():
        print(f"Dataset already exists: {RAW_DATA_DIR}")
        return

    if skip_download:
        raise FileNotFoundError(
            f"Dataset folder was not found: {TRAIN_DIR}\n"
            "Remove --skip-download to download it from Hugging Face."
        )

    print("Downloading MOT17 dataset from Hugging Face...")
    RAW_DATA_DIR.parent.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        local_dir=str(RAW_DATA_DIR),
    )

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(
            "The download completed, but the expected 'train' folder "
            f"was not found inside: {RAW_DATA_DIR}"
        )

    print("Dataset downloaded successfully!")
    print(f"Dataset path: {RAW_DATA_DIR}")


# ---------------------------------------------------------------------
# 2. Dataset structure exploration and integrity check
# ---------------------------------------------------------------------

def explore_dataset() -> list[Path]:
    """Print the dataset structure and check images/GT for each sequence."""
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training directory not found: {TRAIN_DIR}")

    print("\nDataset root contents:")
    print([item.name for item in RAW_DATA_DIR.iterdir()])

    print("\nTraining directory contents:")
    print([item.name for item in TRAIN_DIR.iterdir()])

    sequence_paths = sorted(
        path for path in TRAIN_DIR.iterdir() if path.is_dir()
    )

    print("\nSequence structure and integrity:")
    for sequence_path in sequence_paths:
        print(f"\nSequence: {sequence_path.name}")
        print([item.name for item in sequence_path.iterdir()])

        images_path = sequence_path / "img1"
        gt_path = sequence_path / "gt" / "gt.txt"

        if images_path.exists():
            images = [
                file for file in images_path.iterdir()
                if file.suffix.lower() in IMAGE_EXTENSIONS
            ]
            print("Images:", len(images))
        else:
            print("Images folder: NOT FOUND")

        print("Ground Truth:", gt_path.exists())

    return sequence_paths


# ---------------------------------------------------------------------
# 3. Ground Truth reading and sample visualization
# ---------------------------------------------------------------------

def read_ground_truth(gt_path: Path) -> pd.DataFrame:
    """Read a MOT17 gt.txt file using the notebook's column structure."""
    gt = pd.read_csv(gt_path, header=None)
    gt.columns = GT_COLUMNS
    return gt


def get_sample_sequence() -> tuple[Path, Path, pd.DataFrame, object]:
    """Load the first frame and annotations from MOT17-02-FRCNN."""
    sequence_path = TRAIN_DIR / "MOT17-02-FRCNN"
    images_path = sequence_path / "img1"
    gt_path = sequence_path / "gt" / "gt.txt"

    if not images_path.exists() or not gt_path.exists():
        raise FileNotFoundError(
            "The sample sequence MOT17-02-FRCNN, its img1 folder, "
            "or its gt/gt.txt file is missing."
        )

    image_files = sorted(
        [
            path for path in images_path.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda path: int(path.stem),
    )

    if not image_files:
        raise FileNotFoundError(f"No image frames found in {images_path}")

    image_bgr = cv2.imread(str(image_files[0]))
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_files[0]}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    gt = read_ground_truth(gt_path)

    return sequence_path, image_files[0], gt, image_rgb


def save_ground_truth_visualizations(
    image,
    frame_data: pd.DataFrame,
    pedestrians: pd.DataFrame,
) -> None:
    """Save the sample frame and its Ground Truth/pedestrian boxes."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # First frame
    plt.figure(figsize=(12, 7))
    plt.imshow(image)
    plt.title("MOT17 - First Frame")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mot17_first_frame.png", dpi=150)
    plt.close()

    # All Ground Truth boxes in the first frame
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(image)

    for _, row in frame_data.iterrows():
        x = row["bb_left"]
        y = row["bb_top"]
        w = row["bb_width"]
        h = row["bb_height"]

        rect = patches.Rectangle(
            (x, y),
            w,
            h,
            linewidth=2,
            edgecolor="lime",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x,
            y - 5,
            f'ID: {int(row["id"])}',
            color="yellow",
            fontsize=9,
        )

    ax.set_title("MOT17 - Ground Truth Bounding Boxes")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mot17_ground_truth_boxes.png", dpi=150)
    plt.close(fig)

    # Pedestrian-only boxes
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(image)

    for _, row in pedestrians.iterrows():
        x = row["bb_left"]
        y = row["bb_top"]
        w = row["bb_width"]
        h = row["bb_height"]

        rect = patches.Rectangle(
            (x, y),
            w,
            h,
            linewidth=2,
            edgecolor="lime",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x,
            y - 5,
            f'ID: {int(row["id"])}',
            color="yellow",
            fontsize=9,
        )

    ax.set_title("MOT17 - Pedestrian Ground Truth")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mot17_pedestrian_boxes.png", dpi=150)
    plt.close(fig)

    print(f"\nSample visualizations saved in: {OUTPUT_DIR}")


# ---------------------------------------------------------------------
# 4. Pedestrian filtering and dataset statistics
# ---------------------------------------------------------------------

def filter_pedestrians(gt: pd.DataFrame) -> pd.DataFrame:
    """Keep pedestrian annotations only, matching the notebook filters."""
    return gt[
        (gt["class"] == 1) &
        (gt["confidence"] == 1)
    ].copy()


def analyze_dataset() -> pd.DataFrame:
    """Calculate frame and pedestrian statistics for sequences with GT."""
    results = []

    for sequence_path in sorted(TRAIN_DIR.iterdir()):
        if not sequence_path.is_dir():
            continue

        images_path = sequence_path / "img1"
        gt_path = sequence_path / "gt" / "gt.txt"

        if not (images_path.is_dir() and gt_path.exists()):
            continue

        images = [
            file for file in images_path.iterdir()
            if file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        data = read_ground_truth(gt_path)
        pedestrians = filter_pedestrians(data)

        results.append(
            {
                "Sequence": sequence_path.name,
                "Number of Frames": len(images),
                "Pedestrian Annotations": len(pedestrians),
                "Unique Person IDs": pedestrians["id"].nunique(),
                "Annotated Frames": pedestrians["frame"].nunique(),
            }
        )

    stats_df = pd.DataFrame(results)

    if stats_df.empty:
        raise RuntimeError("No sequences containing both images and GT were found.")

    print("\nDataset statistics:")
    print(stats_df.to_string(index=False))
    print("\nTotal Sequences:", len(stats_df))
    print("Total Frames:", stats_df["Number of Frames"].sum())
    print(
        "Total Pedestrian Annotations:",
        stats_df["Pedestrian Annotations"].sum(),
    )
    print(
        "Total Unique IDs (summed per sequence):",
        stats_df["Unique Person IDs"].sum(),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(OUTPUT_DIR / "mot17_dataset_statistics.csv", index=False)

    # Number of frames per sequence chart
    plt.figure(figsize=(12, 6))
    plt.bar(stats_df["Sequence"], stats_df["Number of Frames"])
    plt.title("Number of Frames per MOT17 Sequence")
    plt.xlabel("Sequence")
    plt.ylabel("Number of Frames")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "frames_per_sequence.png", dpi=150)
    plt.close()

    return stats_df


# ---------------------------------------------------------------------
# 5. MOT17 to YOLO annotation conversion
# ---------------------------------------------------------------------

def convert_to_yolo() -> tuple[int, int]:
    """
    Convert pedestrian Ground Truth boxes from MOT format to YOLO format.

    YOLO label format:
        class_id x_center y_center width height

    All coordinates are normalized to the image dimensions.
    Pedestrian class is represented by YOLO class ID 0.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    sequences = sorted(TRAIN_DIR.glob("*-FRCNN"))
    total_images = 0
    total_annotations = 0

    if not sequences:
        raise FileNotFoundError(
            f"No '*-FRCNN' sequence folders were found in {TRAIN_DIR}"
        )

    for sequence_path in sequences:
        sequence_name = sequence_path.name
        images_path = sequence_path / "img1"
        gt_path = sequence_path / "gt" / "gt.txt"

        if not images_path.exists() or not gt_path.exists():
            continue

        print(f"\nProcessing: {sequence_name}")

        gt = read_ground_truth(gt_path)
        pedestrians = filter_pedestrians(gt)

        sequence_output = PROCESSED_DIR / sequence_name
        labels_output = sequence_output / "labels"
        images_output = sequence_output / "images"

        labels_output.mkdir(parents=True, exist_ok=True)
        images_output.mkdir(parents=True, exist_ok=True)

        grouped = pedestrians.groupby("frame")

        image_files = sorted(
            images_path.glob("*.jpg"),
            key=lambda path: int(path.stem),
        )

        sequence_annotations = 0

        for image_file in image_files:
            frame_number = int(image_file.stem)

            image = cv2.imread(str(image_file))
            if image is None:
                print(f"Warning: could not read {image_file}")
                continue

            image_height, image_width = image.shape[:2]
            yolo_labels = []

            if frame_number in grouped.groups:
                frame_annotations = grouped.get_group(frame_number)

                for _, row in frame_annotations.iterrows():
                    x = row["bb_left"]
                    y = row["bb_top"]
                    w = row["bb_width"]
                    h = row["bb_height"]

                    # Clip boxes to image boundaries
                    x1 = max(0, x)
                    y1 = max(0, y)
                    x2 = min(image_width, x + w)
                    y2 = min(image_height, y + h)

                    box_width = x2 - x1
                    box_height = y2 - y1

                    # Skip invalid boxes
                    if box_width <= 0 or box_height <= 0:
                        continue

                    # Convert to normalized YOLO coordinates
                    x_center = (x1 + x2) / 2 / image_width
                    y_center = (y1 + y2) / 2 / image_height
                    normalized_width = box_width / image_width
                    normalized_height = box_height / image_height

                    yolo_labels.append(
                        f"0 {x_center:.6f} {y_center:.6f} "
                        f"{normalized_width:.6f} {normalized_height:.6f}"
                    )

            # Copy/save image into the processed dataset
            output_image = images_output / image_file.name
            if not cv2.imwrite(str(output_image), image):
                print(f"Warning: could not save {output_image}")
                continue

            # Save one label file per frame, including empty files
            label_file = labels_output / f"{image_file.stem}.txt"
            label_file.write_text("\n".join(yolo_labels), encoding="utf-8")

            total_images += 1
            total_annotations += len(yolo_labels)
            sequence_annotations += len(yolo_labels)

        print("Images processed:", len(image_files))
        print("Pedestrian annotations in Ground Truth:", len(pedestrians))
        print("YOLO annotations written:", sequence_annotations)

    print("\nPreprocessing completed!")
    print("Total images:", total_images)
    print("Total YOLO annotations:", total_annotations)

    return total_images, total_annotations


# ---------------------------------------------------------------------
# 6. YOLO annotation inspection and validation
# ---------------------------------------------------------------------

def inspect_sample_label() -> None:
    """Print the first generated label file for MOT17-02-FRCNN."""
    sample_sequence = PROCESSED_DIR / "MOT17-02-FRCNN"
    labels_dir = sample_sequence / "labels"

    if not labels_dir.exists():
        print("Sample labels folder not found; skipping sample inspection.")
        return

    label_files = sorted(
        labels_dir.glob("*.txt"),
        key=lambda path: int(path.stem),
    )

    if not label_files:
        print("No sample label files found.")
        return

    sample_label = label_files[0]
    print("\nSample label file:", sample_label.name)
    print(sample_label.read_text(encoding="utf-8"))


def validate_yolo_labels() -> tuple[int, int]:
    """Check the number and value ranges of all generated YOLO labels."""
    valid_labels = 0
    invalid_labels = 0

    for label_file in PROCESSED_DIR.rglob("labels/*.txt"):
        with label_file.open("r", encoding="utf-8") as file:
            for line in file:
                values = line.strip().split()

                if len(values) != 5:
                    invalid_labels += 1
                    continue

                try:
                    class_id, xc, yc, width, height = map(float, values)
                except ValueError:
                    invalid_labels += 1
                    continue

                if (
                    class_id == 0
                    and 0 <= xc <= 1
                    and 0 <= yc <= 1
                    and 0 < width <= 1
                    and 0 < height <= 1
                ):
                    valid_labels += 1
                else:
                    invalid_labels += 1

    print("\nYOLO annotation validation:")
    print("Valid YOLO annotations:", valid_labels)
    print("Invalid YOLO annotations:", invalid_labels)

    return valid_labels, invalid_labels


# ---------------------------------------------------------------------
# 7. Processed dataset verification
# ---------------------------------------------------------------------

def verify_saved_dataset() -> None:
    """Print image and label file counts for each processed sequence."""
    print("\nProcessed sequences:")

    for sequence_path in sorted(PROCESSED_DIR.iterdir()):
        if not sequence_path.is_dir():
            continue

        images_dir = sequence_path / "images"
        labels_dir = sequence_path / "labels"

        images_count = (
            len(list(images_dir.iterdir())) if images_dir.exists() else 0
        )
        labels_count = (
            len(list(labels_dir.iterdir())) if labels_dir.exists() else 0
        )

        print(sequence_path.name)
        print("Images:", images_count)
        print("Labels:", labels_count)
        print("----------------------")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare MOT17 pedestrian data and convert GT to YOLO labels."
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Do not download MOT17; use the existing local dataset.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Open plots interactively after saving them.",
    )
    args = parser.parse_args()

    print("========== MOT17 PREPROCESSING ==========")
    print("Project root:", PROJECT_ROOT)
    print("Raw dataset directory:", RAW_DATA_DIR)
    print("Processed dataset directory:", PROCESSED_DIR)

    download_dataset(skip_download=args.skip_download)

    explore_dataset()

    sequence_path, sample_image_path, gt, image = get_sample_sequence()
    print(f"\nSample sequence: {sequence_path.name}")
    print("Sample image:", sample_image_path.name)

    first_frame = 1
    frame_data = gt[gt["frame"] == first_frame]
    print("Number of objects in first frame:", len(frame_data))

    print("\nClasses found in first frame:")
    print(frame_data["class"].value_counts())
    print("\nFirst frame annotations:")
    print(
        frame_data[
            ["id", "bb_left", "bb_top", "bb_width", "bb_height", "class"]
        ].to_string(index=False)
    )

    pedestrians = filter_pedestrians(frame_data)
    print("\nTotal pedestrian objects in first frame:", len(pedestrians))
    print(pedestrians.head().to_string(index=False))

    save_ground_truth_visualizations(image, frame_data, pedestrians)

    analyze_dataset()
    convert_to_yolo()
    inspect_sample_label()
    validate_yolo_labels()
    verify_saved_dataset()

    if args.show_plots:
        # Display the saved images using Matplotlib.
        for image_path in sorted(OUTPUT_DIR.glob("*.png")):
            plot_image = cv2.imread(str(image_path))
            if plot_image is None:
                continue
            plot_image = cv2.cvtColor(plot_image, cv2.COLOR_BGR2RGB)
            plt.figure(figsize=(12, 7))
            plt.imshow(plot_image)
            plt.title(image_path.name)
            plt.axis("off")
            plt.show()

    print("\n========== PREPROCESSING FINISHED ==========")
    print("YOLO dataset saved at:", PROCESSED_DIR)
    print("Statistics and visualizations saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
