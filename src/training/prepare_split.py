from pathlib import Path
import shutil


def main():
    base_dir = Path("data/processed/MOT17_YOLO")
    out_dir = Path("data/processed/MOT17_YOLO_SPLIT")

    train_seqs = [
        "MOT17-02-FRCNN",
        "MOT17-04-FRCNN",
        "MOT17-05-FRCNN",
        "MOT17-09-FRCNN",
        "MOT17-10-FRCNN",
    ]
    val_seqs = [
        "MOT17-11-FRCNN",
        "MOT17-13-FRCNN",
    ]

    for split in ["train", "val"]:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def copy_sequences(seqs, split):
        img_count = 0
        lbl_count = 0
        for seq in seqs:
            src_images = base_dir / seq / "images"
            src_labels = base_dir / seq / "labels"
            for img_path in sorted(src_images.glob("*.jpg")):
                new_name = f"{seq}_{img_path.name}"
                dst_img = out_dir / "images" / split / new_name
                shutil.copy2(img_path, dst_img)
                img_count += 1

                lbl_path = src_labels / f"{img_path.stem}.txt"
                dst_lbl = out_dir / "labels" / split / f"{seq}_{img_path.stem}.txt"
                if lbl_path.exists():
                    shutil.copy2(lbl_path, dst_lbl)
                    lbl_count += 1
                else:
                    dst_lbl.write_text("", encoding="utf-8")
        return img_count, lbl_count

    tr_imgs, tr_lbls = copy_sequences(train_seqs, "train")
    va_imgs, va_lbls = copy_sequences(val_seqs, "val")

    print(f"Train images: {tr_imgs} | Train labels: {tr_lbls}")
    print(f"Val images:   {va_imgs} | Val labels:   {va_lbls}")


if __name__ == "__main__":
    main()