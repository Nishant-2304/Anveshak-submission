"""Tiles -> predictions CSV.

  python predict.py --weights best.pt --images test/images --tiles test/tiles.csv \
      --classes class_list.csv --out predictions.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NC, R1_KNOWN, UNK_ID, deterministic_inference, load_class_list


def box_iou(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def water_fill(counts, budget):
    """Largest per-class quota q with sum(min(n_c, q)) <= budget."""
    if sum(counts) <= budget:
        return max(counts, default=0)
    lo, hi = 0, max(counts)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(c, mid) for c in counts) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def resolve_unknowns(known, unk, guard, relabel):
    """An unknown box sitting on a plausible known box (IoU >= 0.5, known score >= guard): the known class wins."""
    if not len(unk) or not len(known):
        return known, unk
    iou = box_iou(unk[:, :4], known[:, :4])
    iou[:, known[:, 4] < guard] = 0
    hit = iou >= 0.5
    drop = hit.any(1)
    if relabel and drop.any():
        known = known.copy()
        for i in np.where(drop)[0]:
            j = int(np.argmax(np.where(hit[i], known[:, 4], -1)))
            known[j, 4] = max(known[j, 4], unk[i, 4])
    return known, unk[~drop]


def select_rows(det, a, w, h):
    """det: (n,6) xyxy, score, cls -> filtered numpy array following the output rules."""
    det = det[np.isin(det[:, 5], list(R1_KNOWN) + [UNK_ID])]
    det[:, [0, 2]] = det[:, [0, 2]].clip(0, w)
    det[:, [1, 3]] = det[:, [1, 3]].clip(0, h)
    det = det[(det[:, 2] - det[:, 0] >= 1) & (det[:, 3] - det[:, 1] >= 1)]
    known = det[det[:, 5] != UNK_ID]
    unk = det[(det[:, 5] == UNK_ID) & (det[:, 4] >= a.unk_thr)]
    known, unk = resolve_unknowns(known, unk, a.known_guard, a.relabel)
    unk = unk[np.argsort(-unk[:, 4], kind="stable")][: a.max_unk]
    budget = a.max_rows - len(unk)
    per_cls = [known[known[:, 5] == c] for c in np.unique(known[:, 5])]
    # 1000 rows sab classes mein baanto, sirf cars ko mat do
    q = water_fill([len(k) for k in per_cls], budget)
    kept = [k[np.argsort(-k[:, 4], kind="stable")][:q] for k in per_cls]
    return np.concatenate(kept + [unk]) if kept or len(unk) else np.zeros((0, 6))


@torch.no_grad()
def run(model, ims, a, device):
    from ultralytics.utils.nms import non_max_suppression
    x = torch.from_numpy(np.stack(ims)).to(device).permute(0, 3, 1, 2).float() / 255.0
    H, W = x.shape[-2:]
    views = [()]
    if a.tta:
        views.append((-1,))
    if a.tta4:
        views += [(-2,), (-1, -2)]
    outs = []
    for dims in views:
        p = model(x.flip(dims) if dims else x)[0].clone()
        if -1 in dims:
            p[:, 0] = W - p[:, 0]
        if -2 in dims:
            p[:, 1] = H - p[:, 1]
        outs.append(p)
    pred = torch.cat(outs, 2)
    # round 2 wale slots abhi chup
    pred[:, 4 + 40: 4 + 50] = 0
    # NMS ka time limit hatao, warna output GPU ki speed pe depend karega
    return non_max_suppression(pred, conf_thres=a.conf, iou_thres=a.iou, multi_label=True,
                               max_det=a.max_det, nc=NC, max_time_img=1e6, max_nms=150000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="folder of tiles, or a .txt list of image paths")
    ap.add_argument("--tiles", default=None, help="tiles.csv (tile_id,width,height); default: all images, 1024")
    ap.add_argument("--classes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--unk-thr", type=float, default=0.3)
    ap.add_argument("--known-guard", type=float, default=0.5)
    ap.add_argument("--relabel", action="store_true", help="unknown on a known box: known row takes its score")
    ap.add_argument("--max-unk", type=int, default=300)
    ap.add_argument("--max-rows", type=int, default=1000)
    ap.add_argument("--max-det", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tta", action="store_true", help="add a horizontally flipped pass")
    ap.add_argument("--tta4", action="store_true", help="also vertical and both-flipped passes (use with --tta)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    deterministic_inference()
    device = torch.device(f"cuda:{a.device}" if torch.cuda.is_available() and a.device != "cpu" else "cpu")
    from ultralytics import YOLO
    model = YOLO(a.weights).model.float().eval().to(device)

    names = load_class_list(a.classes)
    src = Path(a.images)
    paths = ([Path(p) for p in src.read_text().split()] if src.suffix == ".txt"
             else sorted(p for p in src.iterdir() if p.is_file()))
    dims = {}
    if a.tiles:
        with open(a.tiles, newline="", encoding="utf-8") as f:
            dims = {r["tile_id"]: (int(float(r["width"])), int(float(r["height"]))) for r in csv.DictReader(f)}
        paths = [p for p in paths if p.stem in dims]
    paths = sorted(dict.fromkeys(paths))
    if a.limit:
        paths = paths[: a.limit]

    rows, n_imgs = [], 0
    for i in range(0, len(paths), a.batch):
        chunk = paths[i: i + a.batch]
        ims = [cv2.imread(str(p), cv2.IMREAD_COLOR)[..., ::-1].copy() for p in chunk]
        for p, im, det in zip(chunk, ims, run(model, ims, a, device)):
            w, h = dims.get(p.stem, im.shape[1::-1])
            for x1, y1, x2, y2, s, c in select_rows(det.cpu().numpy().astype(np.float64), a, w, h):
                c = int(c)
                rows.append((p.stem, "unknown" if c == UNK_ID else names[c], round(float(min(max(s, 0), 1)), 5),
                             round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)))
        n_imgs += len(chunk)
        if (i // a.batch) % 50 == 0:
            print(f"{n_imgs}/{len(paths)} tiles", flush=True)

    # validator duplicates pe rota hai
    rows = [r for r in dict.fromkeys(rows) if r[3] < r[5] and r[4] < r[6]]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "class_name", "score", "xmin", "ymin", "xmax", "ymax"])
        wr.writerows(rows)
    print(f"wrote {len(rows)} rows for {n_imgs} tiles -> {a.out}")


if __name__ == "__main__":
    main()
