"""Stage 1 predictions on Set B -> extra labels for old classes and unknowns."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import UNK_ID, load_class_list
from predict import box_iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-thr", type=float, default=0.5)
    ap.add_argument("--gt-overlap", type=float, default=0.3)
    a = ap.parse_args()

    label2id = {v: k for k, v in load_class_list(a.classes).items()}
    pred = pd.read_csv(a.pred, dtype={"image_id": str, "class_name": str})
    pred["class_id"] = pred.class_name.map(label2id)
    # sirf confident purane objects, baaki chhodo
    keep = ((pred.class_id < 30) & (pred.score >= a.base_thr)) | (pred.class_id == UNK_ID)
    pred = pred[keep]

    out = []
    for stem, g in pred.groupby("image_id"):
        lab = Path(a.src) / "dataset_B" / "labels" / f"{stem}.json"
        gt = np.array([o["bbox"] for o in json.load(open(lab, encoding="utf-8"))["annotations"]], float).reshape(-1, 4)
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].values.astype(float)
        ok = (box_iou(boxes, gt).max(1) < a.gt_overlap) if len(gt) else np.ones(len(g), bool)
        out.append(g[ok])
    out = pd.concat(out) if out else pred.iloc[:0]
    out[["image_id", "class_id", "xmin", "ymin", "xmax", "ymax"]].to_csv(a.out, index=False)
    n_unk = int((out.class_id == UNK_ID).sum())
    print(f"pseudo-labels: {len(out) - n_unk} base-class + {n_unk} unknown boxes on {out.image_id.nunique()} "
          f"Set B tiles -> {a.out}")


if __name__ == "__main__":
    main()
