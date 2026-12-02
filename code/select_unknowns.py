"""Pick mining thresholds on the Set B proxy, then write unknown labels for Set A."""
import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

UNK_ID = 50


def rule(df, se, sf, st, smin, smax):
    side = ((df.xmax - df.xmin) * (df.ymax - df.ymin)).clip(lower=0) ** 0.5
    return (df.early_score >= se) & (df.final_score < sf) & (df.stability >= st) & side.between(smin, smax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-size", type=float, default=6)
    ap.add_argument("--max-size", type=float, default=300)
    ap.add_argument("--cap", type=int, default=50, help="max mined unknowns per tile")
    ap.add_argument("--gt-overlap", type=float, default=0.3, help="drop candidates overlapping a label this much")
    a = ap.parse_args()

    df = pd.read_csv(a.cands, dtype={"image_id": str})
    B = df[df.split == "dataset_B"]
    n_gt = sum(len(json.load(open(p, encoding="utf-8"))["annotations"])
               for p in (Path(a.src) / "dataset_B" / "labels").glob("*.json"))
    print(f"proxy: {len(B)} candidate boxes on Set B, {n_gt} Set B objects (classes 30-39) as stand-in unknowns")

    best = None
    rows = []
    for se, sf, st in itertools.product([0.05, 0.1, 0.2, 0.3], [0.05, 0.1, 0.2, 0.3, 1.01], [0.0, 0.5, 0.7]):
        sel = B[rule(B, se, sf, st, a.min_size, a.max_size)]
        tp = int((sel.gt_cls >= 30).sum())
        prec = tp / len(sel) if len(sel) else 0.0
        rec = min(1.0, tp / n_gt) if n_gt else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append((se, sf, st, len(sel), tp, round(prec, 3), round(rec, 3), round(f1, 3)))
        if best is None or f1 > best[-1]:
            best = rows[-1]
    table = pd.DataFrame(rows, columns=["early>=", "final<", "stab>=", "n_pred", "tp", "prec", "rec", "f1"])
    print(table.sort_values("f1", ascending=False).head(12).to_string(index=False))
    se, sf, st = best[:3]
    print(f"\nchosen: early>={se} final<{sf} stability>={st}  (proxy P={best[5]} R={best[6]} F1={best[7]})")
    print("reference without the final-model filter:",
          table[(table['early>='] == se) & (table['final<'] == 1.01) & (table['stab>='] == st)].iloc[0].to_dict())

    # ab asli Set A pe lagao
    A = df[(df.split == "dataset_A") & (df.iou_gt < a.gt_overlap)]
    A = A[rule(A, se, sf, st, a.min_size, a.max_size)]
    A = A.sort_values("early_score", ascending=False).groupby("image_id").head(a.cap)
    out = A.assign(class_id=UNK_ID)[["image_id", "class_id", "xmin", "ymin", "xmax", "ymax"]]
    out.to_csv(a.out, index=False)
    per = out.groupby("image_id").size()
    print(f"\nSet A: {len(out)} mined unknown boxes on {len(per)} tiles "
          f"(median {per.median() if len(per) else 0:.0f}, max {per.max() if len(per) else 0} per tile) -> {a.out}")
    Path(a.out).with_suffix(".thresholds.json").write_text(json.dumps({"early": se, "final": sf, "stab": st}))


if __name__ == "__main__":
    main()
