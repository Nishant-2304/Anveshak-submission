"""Sweep the unknown threshold on the Set B proxy."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oe_score import _match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-json", default=None, help="write the best threshold here")
    a = ap.parse_args()
    pred = pd.read_csv(a.pred, dtype={"image_id": str, "class_name": str})
    stems = set(pred.image_id)
    gt = pd.DataFrame([(p.stem, "unknown", *o["bbox"]) for p in (Path(a.src) / "dataset_B" / "labels").glob("*.json")
                       for o in json.load(open(p, encoding="utf-8"))["annotations"] if p.stem in stems],
                      columns=["image_id", "class_name", "xmin", "ymin", "xmax", "ymax"])
    pu = pred[pred.class_name == "unknown"]
    print(f"{len(gt)} stand-in unknown objects, {len(pu)} unknown predictions before thresholding")
    best = (0.0, 0.3)
    # threshold upar-neeche karke dekho
    for t in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]:
        p = pu[pu.score >= t]
        tp, n = _match(p, gt)
        r = tp.sum() / n if n else 0
        pr = tp.sum() / len(p) if len(p) else 0
        f1 = 2 * r * pr / (r + pr) if r + pr else 0
        print(f"unk_thr={t:<5} n={len(p):<6} U-Prec={pr:.3f} U-Rec={r:.3f} U-F1={f1:.3f}")
        if f1 > best[0]:
            best = (f1, t)
    print(f"best on proxy: unk_thr={best[1]} (U-F1={best[0]:.3f}). Proxy precision is pessimistic: real unknowns "
          f"and unlabelled base objects on Set B count as false positives here.")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps({"unk_thr": best[1], "proxy_u_f1": round(float(best[0]), 4)}))


if __name__ == "__main__":
    main()
