"""Local OE-Score (mAP_K, U-F1, conflict rule).

  python oe_score.py --gt gt.csv --pred preds.csv [--hide-classes ...]
"""
import argparse
import numpy as np
import pandas as pd

UNK = "unknown"
IOU_T = 0.5


def iou_matrix(a, b):
    """a: (N,4), b: (M,4) xyxy -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-12)


# known vs unknown same jagah: jiska score zyada wahi bachega
def apply_conflict_rule(pred):
    """If a known pred and an unknown pred overlap at IoU>=0.5 (same image), keep only the"""
    pred = pred.reset_index(drop=True).copy()
    pred["_row"] = np.arange(len(pred))
    drop = set()
    for _, g in pred.groupby("image_id", sort=False):
        known = g[g.class_name != UNK]
        unk = g[g.class_name == UNK]
        if known.empty or unk.empty:
            continue
        M = iou_matrix(known[["xmin", "ymin", "xmax", "ymax"]].values.astype(float),
                       unk[["xmin", "ymin", "xmax", "ymax"]].values.astype(float))
        ks, us = known.score.values, unk.score.values
        kr, ur = known._row.values, unk._row.values
        for i, j in zip(*np.where(M >= IOU_T)):
            if ks[i] > us[j] or (ks[i] == us[j] and kr[i] < ur[j]):
                drop.add(ur[j])
            else:
                drop.add(kr[i])
    return pred[~pred._row.isin(drop)].drop(columns="_row")


def _match(pred_df, gt_df):
    """Greedy match in descending score order, one GT per pred. Returns (is_tp array sorted by score desc, n_gt)."""
    pred_df = pred_df.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    tp = np.zeros(len(pred_df), bool)
    gt_by_img = {k: g[["xmin", "ymin", "xmax", "ymax"]].values.astype(float) for k, g in gt_df.groupby("image_id")}
    for img, idx in pred_df.groupby("image_id", sort=False).indices.items():
        g = gt_by_img.get(img)
        if g is None:
            continue
        M = iou_matrix(pred_df.loc[idx, ["xmin", "ymin", "xmax", "ymax"]].values.astype(float), g)
        used = np.zeros(len(g), bool)
        for r, k in enumerate(idx):
            ious = np.where(used, -1, M[r])
            j = int(np.argmax(ious))
            if ious[j] >= IOU_T:
                used[j] = True
                tp[k] = True
    return tp, len(gt_df)


def _match_slow(pred_df, gt_df):
    """Reference implementation (row by row), kept for testing."""
    pred_df = pred_df.sort_values("score", ascending=False, kind="stable")
    gt_by_img = {k: g[["xmin", "ymin", "xmax", "ymax"]].values.astype(float) for k, g in gt_df.groupby("image_id")}
    used = {k: np.zeros(len(v), bool) for k, v in gt_by_img.items()}
    tp = np.zeros(len(pred_df), bool)
    for n, (_, r) in enumerate(pred_df.iterrows()):
        g = gt_by_img.get(r.image_id)
        if g is None:
            continue
        ious = iou_matrix(np.array([[r.xmin, r.ymin, r.xmax, r.ymax]], float), g)[0]
        ious[used[r.image_id]] = -1
        j = int(np.argmax(ious))
        if ious[j] >= IOU_T:
            used[r.image_id][j] = True
            tp[n] = True
    return tp, len(gt_df)


def voc_ap(tp, n_gt):
    if n_gt == 0:
        return None
    if len(tp) == 0:
        return 0.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def score(gt, pred, verbose=True):
    pred = apply_conflict_rule(pred)
    known_classes = sorted(set(gt.class_name) - {UNK})
    aps = {}
    for c in known_classes:
        tp, n = _match(pred[pred.class_name == c], gt[gt.class_name == c])
        aps[c] = voc_ap(tp, n)
    aps = {c: a for c, a in aps.items() if a is not None}
    mapk = float(np.mean(list(aps.values()))) if aps else 0.0

    gu, pu = gt[gt.class_name == UNK], pred[pred.class_name == UNK]
    tp, n_gt = _match(pu, gu)
    u_rec = tp.sum() / n_gt if n_gt else 0.0
    u_prec = tp.sum() / len(pu) if len(pu) else 0.0
    u_f1 = 2 * u_rec * u_prec / (u_rec + u_prec) if (u_rec + u_prec) else 0.0
    oe = 100 * 2 * mapk * u_f1 / (mapk + u_f1) if (mapk + u_f1) else 0.0
    out = dict(mAP_K=mapk, U_Rec=u_rec, U_Prec=u_prec, U_F1=u_f1, OE=oe)
    if verbose:
        print(" ".join(f"{k}={v:.4f}" for k, v in out.items()))
    return out, aps


def load(gt_path, pred_path, hide=()):
    gt = pd.read_csv(gt_path, dtype={"image_id": str, "class_name": str})
    pred = pd.read_csv(pred_path, dtype={"image_id": str, "class_name": str})
    if hide:
        gt.loc[gt.class_name.isin(hide), "class_name"] = UNK
    return gt, pred


def selftest():
    gt = pd.DataFrame([
        ("a", "c1", 0, 0, 10, 10), ("a", UNK, 50, 50, 70, 70),
        ("b", "c1", 0, 0, 10, 10), ("b", "c2", 20, 20, 40, 40),
    ], columns=["image_id", "class_name", "xmin", "ymin", "xmax", "ymax"])
    perfect = gt.assign(score=[0.9, 0.8, 0.9, 0.9])
    o, _ = score(gt, perfect, verbose=False)
    assert abs(o["mAP_K"] - 1) < 1e-9 and abs(o["U_F1"] - 1) < 1e-9 and abs(o["OE"] - 100) < 1e-6, o
    spam = pd.concat([perfect, pd.DataFrame([("a", UNK, 0, 0, 10, 10, 0.99)], columns=perfect.columns)])
    o2, _ = score(gt, spam, verbose=False)
    assert o2["mAP_K"] < 1, o2
    spam2 = pd.concat([perfect, pd.DataFrame([("a", UNK, 0, 0, 10, 10, 0.1)], columns=perfect.columns)])
    o3, _ = score(gt, spam2, verbose=False)
    assert abs(o3["mAP_K"] - 1) < 1e-9, o3
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt"); ap.add_argument("--pred")
    ap.add_argument("--hide-classes", nargs="*", default=[])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        g, p = load(a.gt, a.pred, a.hide_classes)
        _, aps = score(g, p)
        print("per-class AP:", {k: round(v, 3) for k, v in aps.items()})
