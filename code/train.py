"""One training stage.

  python train.py --data data.yaml --model yolov8s-p2.yaml --name stage1a --hours 9.8 --device 0,1
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# DDP workers ko bhi anv_trainer dikhna chahiye
os.environ["PYTHONPATH"] = f"{HERE}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"

from anv_trainer import AnvTrainer
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8s-p2.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default="/kaggle/working/runs")
    ap.add_argument("--hours", type=float, default=0, help="training time budget (overrides --epochs)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32, help="total batch over all GPUs")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--freeze", type=int, default=0, help="freeze the first N layers (10 = whole backbone)")
    ap.add_argument("--save-period", type=int, default=2)
    ap.add_argument("--train-rows", default="", help="stage 2 row lock, e.g. 30-39,50 (only these class rows learn)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.resume:
        YOLO(a.model).train(resume=True, trainer=AnvTrainer)
        return

    if a.train_rows:
        # env se jaata hai taaki DDP workers ko bhi mile
        os.environ["ANV_TRAIN_ROWS"] = a.train_rows
    model = YOLO(a.model)
    # .pt se continue karna ho to pretrained=True, warna ultralytics chupke se weights uda deta hai (ho chuka hai)
    continuing = str(a.model).endswith(".pt")
    model.train(
        trainer=AnvTrainer, data=a.data, project=a.project, name=a.name, exist_ok=True,
        pretrained=continuing, epochs=a.epochs, time=a.hours or None, imgsz=a.imgsz, batch=a.batch,
        device=a.device, workers=a.workers, seed=a.seed, deterministic=False, amp=True, cache=False,
        tile=True, val=False, plots=False, save_period=a.save_period,
        optimizer="SGD", lr0=a.lr0, lrf=0.01, momentum=0.937, weight_decay=5e-4,
        warmup_epochs=a.warmup, cos_lr=True, freeze=a.freeze or None,
        # upar se li hui photo hai, ulta-seedha sab chalega
        fliplr=0.5, flipud=0.5, degrees=0.0, scale=0.25, translate=0.1,
        mosaic=1.0, mixup=0.0, close_mosaic=0,
    )


if __name__ == "__main__":
    main()
