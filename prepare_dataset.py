"""Dataset preparation: curate the bundled subset from the raw BARKVN50 download.

Selects the classes with the most images, resizes to a manageable size and
writes the project dataset used by train.py / app.py:

    data/dataset/<class_name>/<n>.jpg     (max side 512 px, JPEG q=88)
    sample_images/                        (a few demo images for the dashboard)

Usage:
    python prepare_dataset.py --raw <path-to-BarkVN-50_mendeley> \
        --out data/dataset --n-classes 8 --per-class 40
"""

from __future__ import annotations

import argparse
import os
import random
import shutil

import cv2

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def count_images(folder: str) -> int:
    return sum(1 for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate the bundled texture dataset")
    ap.add_argument("--raw", required=True, help="path to raw BarkVN-50_mendeley folder")
    ap.add_argument("--out", default="data/dataset", help="output dataset folder")
    ap.add_argument("--n-classes", type=int, default=8)
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    classes = [d for d in os.listdir(args.raw) if os.path.isdir(os.path.join(args.raw, d))]
    classes.sort(key=lambda d: -count_images(os.path.join(args.raw, d)))
    chosen = classes[: args.n_classes]

    print(f"Raw dataset: {len(classes)} classes found. Selecting {args.n_classes}:")
    os.makedirs(args.out, exist_ok=True)
    os.makedirs("sample_images", exist_ok=True)

    for ci, cls in enumerate(chosen, start=1):
        src_dir = os.path.join(args.raw, cls)
        files = [f for f in os.listdir(src_dir) if f.lower().endswith(IMAGE_EXTS)]
        rng.shuffle(files)
        files = files[: args.per_class]

        safe_name = cls.replace(" ", "_").replace(".", "")
        dst_dir = os.path.join(args.out, safe_name)
        os.makedirs(dst_dir, exist_ok=True)

        for i, fname in enumerate(files):
            img = cv2.imread(os.path.join(src_dir, fname))
            if img is None:
                continue
            h, w = img.shape[:2]
            scale = args.max_side / max(h, w)
            if scale < 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(dst_dir, f"{i:03d}.jpg"), img,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        # first image of each class also becomes a dashboard sample image
        sample_path = os.path.join(dst_dir, "000.jpg")
        if os.path.isfile(sample_path):
            shutil.copy(sample_path,
                        os.path.join("sample_images", f"sample_{safe_name}.jpg"))

        print(f"  {ci}. {cls:35s} -> {len(files)} images -> {dst_dir}")

    n_total = sum(count_images(os.path.join(args.out, d)) for d in os.listdir(args.out)
                  if os.path.isdir(os.path.join(args.out, d)))
    print(f"Done. Dataset written to {args.out}: {n_total} images, "
          f"{args.n_classes} classes, max side {args.max_side}px.")


if __name__ == "__main__":
    main()
