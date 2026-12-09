
import argparse
import csv
from pathlib import Path

import cv2
from tqdm import tqdm
from ultralytics import YOLO


# =========================================================
# PATHS AND DEFAULT SETTINGS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "data" / "processed" / "MOT17_YOLO"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "detections"

DEFAULT_MODEL = "yolo11n.pt"

PERSON_CLASS_ID = 0

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# =========================================================
# LOAD YOLO MODEL
# =========================================================

def load_yolo_model(model_path):

    print("\nLoading YOLO model...")

    model = YOLO(model_path)

    print("YOLO model loaded successfully!")

    return model


# =========================================================
# GET DATASET SEQUENCES
# =========================================================

def get_sequences(dataset_dir):

    sequences = sorted(
        folder for folder in dataset_dir.iterdir()
        if folder.is_dir()
        and folder.name.endswith("-FRCNN")
        and (folder / "images").is_dir()
    )

    if not sequences:
        raise FileNotFoundError(
            f"No valid MOT17 sequences found in: {dataset_dir}"
        )

    return sequences


# =========================================================
# GET IMAGES
# =========================================================

def get_sequence_images(sequence_dir, limit=None):

    images_dir = sequence_dir / "images"

    image_paths = sorted(
        image for image in images_dir.iterdir()
        if image.suffix.lower() in IMAGE_EXTENSIONS
    )

    if limit is not None:
        image_paths = image_paths[:limit]

    return image_paths


# =========================================================
# EXTRACT DETECTIONS
# =========================================================

def extract_detections(result, sequence_name, detection_id_start=0):

    detections = []

    if result.boxes is None or len(result.boxes) == 0:
        return detections

    # Bounding box coordinates: x1, y1, x2, y2
    boxes = result.boxes.xyxy.cpu().numpy()

    # Confidence scores
    confidences = result.boxes.conf.cpu().numpy()

    # Class IDs
    class_ids = result.boxes.cls.cpu().numpy().astype(int)

    image_name = Path(result.path).name
    frame_id = Path(result.path).stem

    for i, (box, confidence, class_id) in enumerate(
        zip(boxes, confidences, class_ids)
    ):

        x1, y1, x2, y2 = box

        width = x2 - x1
        height = y2 - y1

        detection = {
            "sequence_name": sequence_name,
            "frame_id": frame_id,
            "detection_id": detection_id_start + i + 1,
            "image_name": image_name,
            "x1": round(float(x1), 2),
            "y1": round(float(y1), 2),
            "x2": round(float(x2), 2),
            "y2": round(float(y2), 2),
            "width": round(float(width), 2),
            "height": round(float(height), 2),
            "confidence": round(float(confidence), 4),
            "class_id": int(class_id),
            "class_name": result.names[int(class_id)]
        }

        detections.append(detection)

    return detections


# =========================================================
# PROCESS ONE SEQUENCE
# =========================================================

def process_sequence(
    model,
    sequence_dir,
    csv_writer,
    confidence_threshold,
    image_size,
    save_visualizations=False,
    visualization_dir=None,
    limit=None,
    device=None
):

    sequence_name = sequence_dir.name

    image_paths = get_sequence_images(sequence_dir, limit)

    if not image_paths:
        print(f"No images found in {sequence_name}")
        return 0, 0

    print(f"\nProcessing sequence: {sequence_name}")
    print(f"Number of images: {len(image_paths)}")

    sequence_detection_count = 0

    # Create visualization directory if requested
    if save_visualizations:
        sequence_output_dir = visualization_dir / sequence_name
        sequence_output_dir.mkdir(parents=True, exist_ok=True)

    # Run YOLO on the sequence images
    results = model.predict(
        source=[str(path) for path in image_paths],
        stream=True,
        classes=[PERSON_CLASS_ID],
        conf=confidence_threshold,
        imgsz=image_size,
        device=device,
        save=False,
        verbose=False
    )

    for result in tqdm(
        results,
        total=len(image_paths),
        desc=sequence_name
    ):

        detections = extract_detections(
            result,
            sequence_name
        )

        # Save detections to CSV
        for detection in detections:
            csv_writer.writerow(detection)

        sequence_detection_count += len(detections)

        # Save annotated image if requested
        if save_visualizations:

            annotated_image = result.plot()

            image_name = Path(result.path).name

            output_image_path = (
                sequence_output_dir / image_name
            )

            cv2.imwrite(
                str(output_image_path),
                annotated_image
            )

    print(f"Images processed: {len(image_paths)}")
    print(f"Pedestrian detections: {sequence_detection_count}")

    return len(image_paths), sequence_detection_count


# =========================================================
# MAIN FUNCTION
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="MOT17 Pedestrian Detection using YOLO11"
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="YOLO model weights path"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size"
    )

    parser.add_argument(
        "--sequence",
        default=None,
        help="Process one sequence only"
    )

    parser.add_argument(
        "--limit-per-sequence",
        type=int,
        default=None,
        help="Maximum number of images per sequence (for testing)"
    )

    parser.add_argument(
        "--save-visualizations",
        action="store_true",
        help="Save images with bounding boxes"
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, e.g. cpu or 0 for GPU"
    )

    args = parser.parse_args()

    # Validate confidence threshold
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    if args.limit_per_sequence is not None:
        if args.limit_per_sequence <= 0:
            parser.error("--limit-per-sequence must be positive")

    print("\n========== YOLO DETECTION ==========")

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Dataset directory: {DATASET_DIR}")
    print(f"Confidence threshold: {args.conf}")
    print(f"Image size: {args.imgsz}")

    # Check dataset directory
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    # Load model
    model = load_yolo_model(args.model)

    # Get sequences
    sequences = get_sequences(DATASET_DIR)

    # Select one sequence if specified
    if args.sequence is not None:

        sequences = [
            sequence for sequence in sequences
            if sequence.name == args.sequence
        ]

        if not sequences:
            raise ValueError(
                f"Sequence not found: {args.sequence}"
            )

    # Create output directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "mot17_detections.csv"

    visualization_dir = OUTPUT_DIR / "visualizations"

    total_images = 0
    total_detections = 0

    fieldnames = [
        "sequence_name",
        "frame_id",
        "detection_id",
        "image_name",
        "x1",
        "y1",
        "x2",
        "y2",
        "width",
        "height",
        "confidence",
        "class_id",
        "class_name"
    ]

    # Save all detections into one CSV file
    with open(
        csv_path,
        mode="w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        # Process each sequence
        for sequence in sequences:

            images_count, detections_count = process_sequence(
                model=model,
                sequence_dir=sequence,
                csv_writer=writer,
                confidence_threshold=args.conf,
                image_size=args.imgsz,
                save_visualizations=args.save_visualizations,
                visualization_dir=visualization_dir,
                limit=args.limit_per_sequence,
                device=args.device
            )

            total_images += images_count
            total_detections += detections_count

    # Final summary
    print("\n========== DETECTION COMPLETED ==========")

    print(f"Total sequences: {len(sequences)}")
    print(f"Total images processed: {total_images}")
    print(f"Total pedestrian detections: {total_detections}")

    print(f"\nDetection CSV saved at:\n{csv_path}")

    if args.save_visualizations:
        print(
            f"Visualizations saved at:\n{visualization_dir}"
        )

    print("\nYOLO Detection finished successfully!")


# =========================================================
# SCRIPT ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
