from pathlib import Path
import shutil
from PIL import Image


def clean_split(split_dir: Path, quarantine_dir: Path):
    images_dir = split_dir / "images" / split_dir.name
    labels_dir = split_dir / "labels" / split_dir.name


def clean_dataset(dataset_root: Path, quarantine_root: Path):
    valid_count = {"train": 0, "val": 0}
    corrupt_count = {"train": 0, "val": 0}

    for split in ["train", "val"]:
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split
        q_img_dir = quarantine_root / "images" / split
        q_lbl_dir = quarantine_root / "labels" / split
        q_img_dir.mkdir(parents=True, exist_ok=True)
        q_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(img_dir.glob("*.jpg")):
            is_valid = False
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    im.convert("RGB")
                if img_path.stat().st_size > 500:
                    is_valid = True
            except Exception:
                is_valid = False

            if is_valid:
                valid_count[split] += 1
            else:
                corrupt_count[split] += 1
                shutil.move(str(img_path), str(q_img_dir / img_path.name))
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if lbl_path.exists():
                    shutil.move(str(lbl_path), str(q_lbl_dir / lbl_path.name))

    print(f"Train -> Valid: {valid_count['train']} | Moved corrupt: {corrupt_count['train']}")
    print(f"Val   -> Valid: {valid_count['val']} | Moved corrupt: {corrupt_count['val']}")


def main():
    dataset_root = Path("data/processed/MOT17_YOLO_SPLIT")
    quarantine_root = Path("data/processed/MOT17_YOLO_CORRUPT")
    clean_dataset(dataset_root, quarantine_root)


if __name__ == "__main__":
    main()