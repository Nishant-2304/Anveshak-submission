"""Mine unknown candidates: early checkpoint vs final checkpoint, plus a flip check.

  python mine.py --early epochN.pt --final last.pt --src DATA --out cands.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NC

KNOWN_CH = slice(4, 4 + 40)


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


class Tiles(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        split, stem, img_path, label_path = self.items[i]
        im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)[..., ::-1].copy()
        gt = np.zeros((0, 5))
        if label_path:
            d = json.load(open(label_path, encoding="utf-8"))
            if d["annotations"]:
                gt = np.array([[*o["bbox"], o["class_id"]] for o in d["annotations"]], float)
        return split, stem, torch.from_numpy(im).permute(2, 0, 1), gt


def agnostic(pred, conf, iou, max_det):
    from ultralytics.utils.nms import non_max_suppression
    p = pred.clone()
    p[:, 4 + 40:] = 0
    return non_max_suppression(p.float(), conf_thres=conf, iou_thres=iou, agnostic=True, max_det=max_det,
                               nc=NC, max_time_img=1e6)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--early", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--splits", nargs="+", default=["dataset_A", "dataset_B"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-early", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    dev = torch.device(f"cuda:{a.device}" if torch.cuda.is_available() and a.device != "cpu" else "cpu")
    half = dev.type == "cuda"
    from ultralytics import YOLO
    load = lambda w: (YOLO(w).model.half() if half else YOLO(w).model.float()).eval().to(dev)
    early, final = load(a.early), load(a.final)

    items = []
    for split in a.splits:
        root = Path(a.src) / split
        imgs = {p.stem: p for p in (root / "images").iterdir()}
        stems = sorted(imgs)[: a.limit or None]
        items += [(split, s, imgs[s], root / "labels" / f"{s}.json") for s in stems]
    dl = torch.utils.data.DataLoader(Tiles(items), batch_size=a.batch, num_workers=a.workers,
                                     collate_fn=lambda b: list(zip(*b)))

    f = open(a.out, "w", newline="", encoding="utf-8")
    wr = csv.writer(f)
    wr.writerow(["split", "image_id", "xmin", "ymin", "xmax", "ymax", "early_score", "early_cls", "stability",
                 "final_score", "final_cls", "iou_gt", "gt_cls"])
    done = 0
    for splits, stems, ims, gts in dl:
        x = torch.stack(ims).to(dev)
        x = (x.half() if half else x.float()) / 255.0
        W = x.shape[-1]
        pe = early(x)[0]
        pf = early(x.flip(-1))[0].clone()
        # flip wapas seedha
        pf[:, 0] = W - pf[:, 0]
        de = agnostic(pe, a.min_early, 0.5, 300)
        dfl = agnostic(pf, a.min_early, 0.5, 300)
        dfin = agnostic(final(x)[0], 0.01, 0.5, 1000)
        for split, stem, gt, e, ef, fn in zip(splits, stems, gts, de, dfl, dfin):
            e, ef, fn = (t.float().cpu().numpy() for t in (e, ef, fn))
            for t in (e, ef, fn):
                t[:, :4] = t[:, :4].clip(0, W)
            if not len(e):
                continue
            stab = box_iou(e[:, :4], ef[:, :4]).max(1) if len(ef) else np.zeros(len(e))
            # early ne pakda, final ne ignore kiya -> unknown ka shak
            m = box_iou(e[:, :4], fn[:, :4])
            hit = m >= 0.5
            fscore = np.where(hit, fn[None, :, 4], 0).max(1) if len(fn) else np.zeros(len(e))
            fcls = np.where(hit.any(1), fn[np.where(hit, fn[None, :, 4], -1).argmax(1), 5], -1) if len(fn) \
                else -np.ones(len(e))
            g = box_iou(e[:, :4], gt[:, :4]) if len(gt) else np.zeros((len(e), 0))
            iou_gt = g.max(1) if g.shape[1] else np.zeros(len(e))
            gcls = np.where(iou_gt >= 0.5, gt[g.argmax(1), 4], -1) if g.shape[1] else -np.ones(len(e))
            for k in range(len(e)):
                wr.writerow([split, stem, *np.round(e[k, :4], 1), round(float(e[k, 4]), 4), int(e[k, 5]),
                             round(float(stab[k]), 3), round(float(fscore[k]), 4), int(fcls[k]),
                             round(float(iou_gt[k]), 3), int(gcls[k])])
        done += len(stems)
        if done % 800 < a.batch:
            print(f"{done}/{len(items)} tiles", flush=True)
    f.close()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
