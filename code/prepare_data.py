"""JSON labels -> YOLO dataset (holdout split, repeat-factor sampling, extra labels).

  python prepare_data.py --src DATA --split dataset_A --out /tmp/anv/A
"""
import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import TILE, UNK_ID, load_class_list, model_names


def read_extra(path):
    extra = defaultdict(list)
    if path:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                extra[r["image_id"]].append((int(float(r["class_id"])),
                                             *(float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return extra


def yolo_line(c, x1, y1, x2, y2, w, h):
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder containing dataset_A/, dataset_B/, class_list.csv")
    ap.add_argument("--split", required=True, choices=["dataset_A", "dataset_B"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--empty-keep", type=float, default=0.25, help="fraction of label-free tiles kept for training")
    ap.add_argument("--rfs-t", type=float, default=0.1, help="repeat-factor threshold (higher = more repeats)")
    ap.add_argument("--rfs-max", type=int, default=6)
    ap.add_argument("--extra-labels", default=None)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N tiles (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    split = src / a.split
    cls = load_class_list(src / "class_list.csv")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    img_by_stem = {p.stem: p for p in (split / "images").iterdir()}
    label_files = sorted((split / "labels").glob("*.json"))
    if a.limit:
        label_files = label_files[: a.limit]
    extra = read_extra(a.extra_labels)

    tiles = []
    gt_rows = {}
    for lf in label_files:
        d = json.load(open(lf, encoding="utf-8"))
        stem = lf.stem
        w, h = d.get("width", TILE), d.get("height", TILE)
        boxes = [(o["class_id"], *o["bbox"]) for o in d["annotations"]] + extra.get(stem, [])
        lines = [ln for b in boxes if (ln := yolo_line(*b, w, h))]
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        img_dst = out / "images" / (stem + img_by_stem[stem].suffix)
        # kaggle input read-only hai, symlink se kaam chalao
        if not img_dst.exists():
            img_dst.symlink_to(img_by_stem[stem])
        tiles.append((stem, {b[0] for b in boxes}, len(boxes)))
        gt_rows[stem] = [(cls[o["class_id"]], *o["bbox"]) for o in d["annotations"]]

    rng = random.Random(a.seed)
    order = list(range(len(tiles)))
    rng.shuffle(order)
    n_val = int(len(tiles) * a.val_frac)
    val_idx = set(order[:n_val])
    train = [t for i, t in enumerate(tiles) if i not in val_idx]
    val = [t for i, t in enumerate(tiles) if i in val_idx] or train[:8]

    # rare classes ko zyada baar dikhao, warna model sirf cars seekhega
    freq = Counter(c for _, cs, _ in train for c in cs if c != UNK_ID)
    n = max(len(train), 1)
    r_cls = {c: min(a.rfs_max, max(1.0, math.sqrt(a.rfs_t / (f / n)))) for c, f in freq.items()}
    train_list = []
    for stem, cs, k in train:
        if k == 0 and rng.random() > a.empty_keep:
            continue
        r = max([r_cls.get(c, 1.0) for c in cs if c != UNK_ID] or [1.0])
        reps = int(r) + (rng.random() < r - int(r))
        train_list += [str((out / "images" / (stem + img_by_stem[stem].suffix)).absolute())] * reps

    (out / "train.txt").write_text("\n".join(train_list) + "\n")
    (out / "val.txt").write_text("\n".join(
        str((out / "images" / (s + img_by_stem[s].suffix)).absolute()) for s, _, _ in val) + "\n")
    names = model_names(cls)
    yaml_lines = [f"path: {out.absolute()}", f"train: {(out / 'train.txt').absolute()}",
                  f"val: {(out / 'val.txt').absolute()}", "names:"] + [f"  {i}: '{names[i]}'" for i in names]
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n")
    with open(out / "val_gt.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "class_name", "xmin", "ymin", "xmax", "ymax"])
        for s, _, _ in val:
            for r in gt_rows[s]:
                wr.writerow([s, *r])

    print(f"{a.split}: {len(tiles)} tiles | train {len(train)} -> {len(train_list)} list entries after "
          f"empty-drop + repeat-factor | val {len(val)}")
    print("repeat factors (class: r):", {c: round(r, 2) for c, r in sorted(r_cls.items()) if r > 1})
    print("data yaml:", out / "data.yaml")


if __name__ == "__main__":
    main()
