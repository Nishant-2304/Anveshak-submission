"""Quick dataset stats.

  python eda.py <round1 dir> > eda_report.txt
"""
import csv, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1])


def pct(xs, ps=(5, 25, 50, 75, 95, 99)):
    if not xs:
        return {}
    xs = sorted(xs)
    return {p: round(xs[min(len(xs) - 1, int(len(xs) * p / 100))], 1) for p in ps}


classes = list(csv.DictReader(open(root / "class_list.csv", encoding="utf-8")))
print(f"class_list rows: {len(classes)}  first: {classes[0]}  last 3: {classes[-3:]}")
cid2label = {int(r["class_id"]): r["label"] for r in classes}

S = {}
for s in ("dataset_A", "dataset_B"):
    cnt, imgs = Counter(), defaultdict(set)
    per_img, sizes, aspects = [], [], []
    empty = mismatch = 0
    files = list((root / s / "labels").glob("*.json"))
    for p in files:
        d = json.load(open(p, encoding="utf-8"))
        a = d["annotations"]
        per_img.append(len(a))
        empty += not a
        for o in a:
            c = o["class_id"]
            cnt[c] += 1
            imgs[c].add(p.stem)
            x1, y1, x2, y2 = o["bbox"]
            w, h = x2 - x1, y2 - y1
            sizes.append(math.sqrt(max(w * h, 0)))
            aspects.append(w / max(h, 1e-6))
            mismatch += cid2label.get(c) != o["label"]
    S[s] = (cnt, imgs)
    n = len(sizes)
    print(f"\n=== {s}: {len(files)} label files, {n} objects, {empty} empty tiles, class/label mismatches: {mismatch}")
    print("objects/tile pct:", pct(per_img), "max:", max(per_img or [0]))
    print("sqrt(box area) px pct:", pct(sizes))
    print("aspect w/h pct:", pct(aspects))
    for t in (16, 24, 32, 64):
        print(f"  frac objects with sqrt-area < {t}px: {sum(x < t for x in sizes) / max(n, 1):.3f}")
    gb = sum(f.stat().st_size for f in (root / s / "images").iterdir()) / 1e9
    print(f"image folder size: {gb:.2f} GB")

gb = sum(f.stat().st_size for f in (root / "test" / "images").iterdir()) / 1e9
print(f"\ntest image folder size: {gb:.2f} GB")
for s in ("dataset_A", "dataset_B", "test"):
    dims = Counter((r["width"], r["height"]) for r in csv.DictReader(open(root / s / "tiles.csv", encoding="utf-8")))
    print(f"{s} tile sizes: {dict(dims)}")

# kaunsi class kahan hai
(cA, iA), (cB, iB) = S["dataset_A"], S["dataset_B"]
print("\nclass_id label        A_objs A_imgs | B_objs B_imgs")
for c in sorted(set(cid2label) | set(cA) | set(cB)):
    print(f"{c:>8} {cid2label.get(c, '?'):<12} {cA[c]:>7} {len(iA[c]):>6} | {cB[c]:>6} {len(iB[c]):>6}")
print("\nclasses only in B:", sorted(set(cB) - set(cA)))
print("classes only in A:", sorted(set(cA) - set(cB)))
print("class ids in labels but not in class_list:", sorted((set(cA) | set(cB)) - set(cid2label)))

try:
    from PIL import Image
    f = next((root / "dataset_A" / "images").iterdir())
    im = Image.open(f)
    print(f"\nsample image {f.name}: mode={im.mode} size={im.size}")
except Exception as e:
    print("\n(PIL not available or failed:", e, ")")
