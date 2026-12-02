"""Draw predicted boxes and crops to eyeball them.

  python view_boxes.py --csv preds.csv --images <images dir> --out viz
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def iou_one(b, boxes):
    ix = np.clip(np.minimum(b[2], boxes[:, 2]) - np.maximum(b[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], boxes[:, 3]) - np.maximum(b[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(np.asarray(b)) + area(boxes) - inter + 1e-9)


def breakdown(df, r, k=3):
    """Known-class rows at the same place as unknown box r (IoU >= 0.5), highest first."""
    g = df[(df.image_id == r.image_id) & (df.class_name != "unknown")]
    if g.empty:
        return []
    m = iou_one((r.xmin, r.ymin, r.xmax, r.ymax), g[["xmin", "ymin", "xmax", "ymax"]].values.astype(float)) >= 0.5
    g = g[m].sort_values("score", ascending=False).drop_duplicates("class_name").head(k)
    return list(zip(g.class_name, g.score))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="viz")
    ap.add_argument("--cls", default="unknown", help="class to make crops of")
    ap.add_argument("--n-crops", type=int, default=64)
    ap.add_argument("--n-tiles", type=int, default=6)
    ap.add_argument("--min-known", type=float, default=0.3, help="known boxes drawn on tiles above this score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--breakdown", action="store_true",
                    help="label each crop with the top known-class scores at the same place, and write a CSV table")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs = {p.stem: p for p in Path(a.images).iterdir() if p.is_file()}
    df = pd.read_csv(a.csv, dtype={"image_id": str, "class_name": str})
    df = df[df.image_id.isin(imgs)]
    sel = df[df.class_name == a.cls].sort_values("score", ascending=False)
    if sel.empty:
        print(f"no '{a.cls}' rows in {a.csv}")
        return
    print(f"{len(sel)} '{a.cls}' boxes on {sel.image_id.nunique()} tiles; score quartiles:",
          sel.score.quantile([0.25, 0.5, 0.75]).round(3).tolist())

    half = a.n_crops // 2
    picks = pd.concat([sel.head(half), sel.iloc[half:].sample(min(len(sel) - half, a.n_crops - half),
                                                              random_state=a.seed)]) if len(sel) > half else sel
    cell, cols = 160, 8
    lab = 28 if a.breakdown else 14
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + lab)), "white")
    table = []
    draw_s = ImageDraw.Draw(sheet)
    cache = {}
    for k, r in enumerate(picks.itertuples(index=False)):
        if r.image_id not in cache:
            cache = {r.image_id: Image.open(imgs[r.image_id]).convert("RGB")}
        im = cache[r.image_id]
        cx, cy = (r.xmin + r.xmax) / 2, (r.ymin + r.ymax) / 2
        # thoda context bhi dikhe
        side = max(48, 2.5 * max(r.xmax - r.xmin, r.ymax - r.ymin))
        box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
        crop = im.crop(tuple(int(v) for v in box)).resize((cell, cell), Image.NEAREST)
        s = cell / side
        ImageDraw.Draw(crop).rectangle([(r.xmin - box[0]) * s, (r.ymin - box[1]) * s,
                                        (r.xmax - box[0]) * s, (r.ymax - box[1]) * s], outline="red", width=2)
        x0, y0 = (k % cols) * cell, (k // cols) * (cell + lab)
        sheet.paste(crop, (x0, y0))
        draw_s.text((x0 + 2, y0 + cell), f"{a.cls[:3]} {r.score:.2f}  tile {r.image_id[:6]}", fill="black")
        if a.breakdown:
            bd = breakdown(df, r)
            draw_s.text((x0 + 2, y0 + cell + 13), "  ".join(f"{c[:4]} {s_:.2f}" for c, s_ in bd[:2]) or "no known score",
                        fill=(0, 90, 0))
            table.append(dict(image_id=r.image_id, xmin=r.xmin, ymin=r.ymin, xmax=r.xmax, ymax=r.ymax,
                              unknown=round(r.score, 3), **{f"known{i+1}": f"{c} {s_:.3f}" for i, (c, s_) in enumerate(bd)}))
    sheet.save(out / f"crops_{a.cls}.png")
    if a.breakdown:
        pd.DataFrame(table).to_csv(out / f"breakdown_{a.cls}.csv", index=False)

    for tid in rng.sample(sorted(sel.image_id.unique()), min(a.n_tiles, sel.image_id.nunique())):
        im = Image.open(imgs[tid]).convert("RGB")
        d = ImageDraw.Draw(im)
        g = df[df.image_id == tid]
        for r in g[(g.class_name != "unknown") & (g.score >= a.min_known)].itertuples(index=False):
            d.rectangle([r.xmin, r.ymin, r.xmax, r.ymax], outline=(0, 220, 0), width=1)
        for r in g[g.class_name == "unknown"].itertuples(index=False):
            d.rectangle([r.xmin, r.ymin, r.xmax, r.ymax], outline=(255, 0, 0), width=2)
        im.save(out / f"tile_{tid}.png")
    print(f"saved crops_{a.cls}.png and {min(a.n_tiles, sel.image_id.nunique())} tiles to {out.resolve()}")


if __name__ == "__main__":
    main()
