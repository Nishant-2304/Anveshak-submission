"""Sweep unknown threshold / guard / relabel on the Set A holdout."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oe_score import iou_matrix, score
from predict import resolve_unknowns

COLS = ["xmin", "ymin", "xmax", "ymax", "score"]


def apply(pred, unk_thr, guard, relabel):
    out = []
    for img, g in pred.groupby("image_id", sort=False):
        k = g[g.class_name != "unknown"]
        u = g[(g.class_name == "unknown") & (g.score >= unk_thr)]
        kn = np.c_[k[COLS].values, np.arange(len(k))]
        un = np.c_[u[COLS].values, np.arange(len(u))]
        kn, un = resolve_unknowns(kn, un, guard, relabel)
        k = k.assign(score=kn[:, 4]) if len(k) else k
        out += [k, u.iloc[un[:, 5].astype(int)] if len(u) else u]
    return pd.concat(out, ignore_index=True)


def wrong_unknowns(pred, gt):
    u = pred[pred.class_name == "unknown"]
    if u.empty:
        return 0.0
    gtb = {k: g[["xmin", "ymin", "xmax", "ymax"]].values.astype(float) for k, g in gt.groupby("image_id")}
    bad = 0
    for img, g in u.groupby("image_id"):
        if img in gtb:
            bad += int((iou_matrix(g[["xmin", "ymin", "xmax", "ymax"]].values.astype(float), gtb[img]) >= 0.5)
                       .any(1).sum())
    return bad / len(u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--max-wrong", type=float, default=0.15)
    a = ap.parse_args()
    pred = pd.read_csv(a.pred, dtype={"image_id": str, "class_name": str})
    gt = pd.read_csv(a.gt, dtype={"image_id": str, "class_name": str})
    n_tiles = gt.image_id.nunique() or 1

    gtb = {k: g[["xmin", "ymin", "xmax", "ymax"]].values.astype(float) for k, g in gt.groupby("image_id")}
    diag = []
    for img, g in pred.groupby("image_id"):
        u = g[(g.class_name == "unknown") & (g.score >= 0.25)]
        k = g[g.class_name != "unknown"]
        if u.empty:
            continue
        ub = u[["xmin", "ymin", "xmax", "ymax"]].values.astype(float)
        best = (np.where(iou_matrix(ub, k[["xmin", "ymin", "xmax", "ymax"]].values.astype(float)) >= 0.5,
                         k.score.values[None, :], 0).max(1) if len(k) else np.zeros(len(u)))
        on_gt = (iou_matrix(ub, gtb[img]) >= 0.5).any(1) if img in gtb else np.zeros(len(u), bool)
        diag += list(zip(best, on_gt))
    if diag:
        d = pd.DataFrame(diag, columns=["best_known", "on_labelled_object"])
        d["bin"] = pd.cut(d.best_known, [-0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])
        print("unknown boxes (score >= 0.25) by their best known-class score at the same place:")
        print(d.groupby("bin", observed=False).agg(n=("on_labelled_object", "size"),
                                                   share_on_labelled_known=("on_labelled_object", "mean"))
              .round(3).to_string(), "\n")

    rows = []
    for t, g, rl in itertools.product([0.25, 0.3, 0.35, 0.4, 0.5], [0.1, 0.2, 0.3, 0.5, 1.1], [False, True]):
        p = apply(pred, t, g, rl)
        m, _ = score(gt, p, verbose=False)
        rows.append(dict(unk_thr=t, guard=g, relabel=rl, mAP_K=round(m["mAP_K"], 4),
                         wrong_unk=round(wrong_unknowns(p, gt), 3),
                         unk_per_tile=round((p.class_name == "unknown").sum() / n_tiles, 2)))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    # decision time
    rl = bool(df.groupby("relabel").mAP_K.mean().idxmax())
    cand = df[(df.relabel == rl) & (df.wrong_unk <= a.max_wrong)]
    cand = cand[cand.mAP_K >= cand.mAP_K.max() - 0.005] if len(cand) else df[df.relabel == rl]
    best = cand.sort_values(["unk_per_tile", "mAP_K"], ascending=False).iloc[0].to_dict()
    print("\nrule: relabel by higher average mAP_K; wrong_unk <= %.2f; mAP_K within 0.005 of best; then most unknowns"
          % a.max_wrong)
    print("chosen:", best)
    print("reference, current settings (unk_thr 0.4, guard 0.5, no relabel):",
          df[(df.unk_thr == 0.4) & (df.guard == 0.5) & (~df.relabel)].iloc[0].to_dict())
    Path(a.out_json).write_text(json.dumps({k: (bool(v) if k == "relabel" else float(v)) for k, v in best.items()}))


if __name__ == "__main__":
    main()
