"""Paste Set B few-shot objects into Set B's empty tiles (keeps their pseudo-labels).

  python make_copypaste.py --src DATA --pseudo pseudo_B.csv --out /tmp/data2
"""
import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def transform_box(box, cw, ch, hflip, vflip, k):
    x1, y1, x2, y2 = box
    if hflip:
        x1, x2 = cw - x2, cw - x1
    if vflip:
        y1, y2 = ch - y2, ch - y1
    for _ in range(k):
        x1, y1, x2, y2 = y1, cw - x2, y2, cw - x1
        cw, ch = ch, cw
    return x1, y1, x2, y2


def ioa(box, boxes):
    """Fraction of each box in `boxes` covered by `box`."""
    if not len(boxes):
        return np.zeros(0)
    boxes = np.asarray(boxes, float)
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return ix * iy / np.maximum(area, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--pseudo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-empty", type=int, default=2, help="synthetic tiles made from each empty tile")
    ap.add_argument("--min-objs", type=int, default=3)
    ap.add_argument("--max-objs", type=int, default=6)
    ap.add_argument("--margin", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    src, out = Path(a.src), Path(a.out)
    sb, ob = src / "dataset_B", out / "dataset_B"
    (ob / "images").mkdir(parents=True, exist_ok=True)
    (ob / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "class_list.csv", out / "class_list.csv")

    imgs = {p.stem: p for p in (sb / "images").iterdir()}
    labels, objects, empty = {}, defaultdict(list), []
    for lf in sorted((sb / "labels").glob("*.json")):
        d = json.load(open(lf, encoding="utf-8"))
        labels[lf.stem] = d
        shutil.copy2(lf, ob / "labels" / lf.name)
        dst = ob / "images" / imgs[lf.stem].name
        if not dst.exists():
            dst.symlink_to(imgs[lf.stem])
        if d["annotations"]:
            for o in d["annotations"]:
                objects[o["class_id"]].append((lf.stem, o["bbox"]))
        else:
            empty.append(lf.stem)
    pseudo = pd.read_csv(a.pseudo, dtype={"image_id": str})
    pseudo_by = {k: g[["class_id", "xmin", "ymin", "xmax", "ymax"]].values.tolist() for k, g in pseudo.groupby("image_id")}
    extra = [list(r) for r in pseudo[["image_id", "class_id", "xmin", "ymin", "xmax", "ymax"]].itertuples(index=False)]

    cache = {}
    def load(stem):
        if stem not in cache:
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
            cache[stem] = cv2.imread(str(imgs[stem]), cv2.IMREAD_COLOR)
        return cache[stem]

    classes = sorted(objects)
    tiles_rows = [(s, d.get("width", 1024), d.get("height", 1024)) for s, d in labels.items()]
    made = 0
    for stem in empty:
        for rep in range(a.per_empty):
            canvas = load(stem).copy()
            H, W = canvas.shape[:2]
            pasted = []
            for _ in range(rng.randint(a.min_objs, a.max_objs)):
                # har class ko barabar mauka
                c = rng.choice(classes)
                s_stem, (x1, y1, x2, y2) = rng.choice(objects[c])
                im = load(s_stem)
                cx1, cy1 = max(0, int(x1) - a.margin), max(0, int(y1) - a.margin)
                cx2, cy2 = min(im.shape[1], int(np.ceil(x2)) + a.margin), min(im.shape[0], int(np.ceil(y2)) + a.margin)
                crop = im[cy1:cy2, cx1:cx2]
                ch, cw = crop.shape[:2]
                if cw < 2 or ch < 2 or cw >= W or ch >= H:
                    continue
                hf, vf, k = rng.random() < 0.5, rng.random() < 0.5, rng.randint(0, 3)
                box = transform_box((x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1), cw, ch, hf, vf, k)
                if hf:
                    crop = crop[:, ::-1]
                if vf:
                    crop = crop[::-1]
                crop = np.rot90(crop, k)
                ch, cw = crop.shape[:2]
                for _try in range(20):
                    px, py = rng.randint(0, W - cw), rng.randint(0, H - ch)
                    b = (px + box[0], py + box[1], px + box[2], py + box[3])
                    if not pasted or ioa((px, py, px + cw, py + ch), [p[1] for p in pasted]).max() < 0.1:
                        canvas[py:py + ch, px:px + cw] = crop
                        pasted.append((c, b, (px, py, px + cw, py + ch)))
                        break
            if not pasted:
                continue
            new = f"{stem}_cp{rep}"
            cv2.imwrite(str(ob / "images" / f"{new}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
            ann = [{"label": "", "class_id": c, "obj_id": f"cp{i}", "bbox": [round(v, 1) for v in b]}
                   for i, (c, b, _) in enumerate(pasted)]
            json.dump({"tile_id": new, "width": W, "height": H, "bbox_format": "xyxy", "annotations": ann},
                      open(ob / "labels" / f"{new}.json", "w", encoding="utf-8"))
            for row in pseudo_by.get(stem, []):
                covered = max(ioa(p[2], [row[1:]])[0] for p in pasted)
                if covered < 0.3:
                    extra.append([new, int(row[0]), *row[1:]])
            tiles_rows.append((new, W, H))
            made += 1

    with open(ob / "tiles.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["tile_id", "width", "height"])
        wr.writerows(tiles_rows)
    with open(out / "extra.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "class_id", "xmin", "ymin", "xmax", "ymax"])
        wr.writerows(extra)
    per_cls = {c: len(v) for c, v in sorted(objects.items())}
    print(f"few-shot objects available per class: {per_cls}")
    print(f"made {made} synthetic tiles from {len(empty)} empty Set B tiles -> {ob}")


if __name__ == "__main__":
    main()
