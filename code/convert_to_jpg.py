"""TIF -> JPEG (q95) for Set A/B, so the Kaggle upload is smaller.

  python convert_to_jpg.py <round1 dir> <out dir>
"""
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

QUALITY = 95


def convert(job):
    src, dst = job
    if not dst.exists():
        with Image.open(src) as im:
            im.convert("RGB").save(dst, "JPEG", quality=QUALITY)
    return dst.stat().st_size


def main():
    src_root, dst_root = Path(sys.argv[1]), Path(sys.argv[2])
    jobs = []
    for split in ("dataset_A", "dataset_B"):
        (dst_root / split / "images").mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_root / split / "labels", dst_root / split / "labels", dirs_exist_ok=True)
        shutil.copy2(src_root / split / "tiles.csv", dst_root / split / "tiles.csv")
        for f in sorted((src_root / split / "images").iterdir()):
            jobs.append((f, dst_root / split / "images" / (f.stem + ".jpg")))
    for name in ("class_list.csv", "validate_predictions.py"):
        shutil.copy2(src_root / name, dst_root / name)

    total = 0
    # saare cores lagao, 10k images hain
    with ProcessPoolExecutor() as ex:
        for i, size in enumerate(ex.map(convert, jobs, chunksize=32), 1):
            total += size
            if i % 500 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} images done, {total / 1e9:.2f} GB so far", flush=True)
    print("Finished. Output folder:", dst_root)


if __name__ == "__main__":
    main()
