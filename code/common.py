"""Shared constants and helpers."""
import csv
import os
import random
from pathlib import Path

import numpy as np

NC = 51
UNK_ID = 50
R1_KNOWN = range(0, 40)
R2_SLOTS = range(40, 50)
TILE = 1024


def find_dir(marker, base="/kaggle/input", max_depth=6):
    """Return the folder under `base` that contains `marker` (e.g. 'dataset_A/tiles.csv')."""
    # kaggle har baar folder alag jagah daalta hai, isliye dhoondo
    base = Path(base)
    level = [base]
    for _ in range(max_depth):
        for d in level:
            if (d / marker).exists():
                return d
        level = [c for d in level for c in d.iterdir() if c.is_dir()]
    raise FileNotFoundError(f"could not find '{marker}' under {base}")


def load_class_list(path):
    """class_id -> label code, from class_list.csv (includes the 'unknown' row)."""
    with open(path, newline="", encoding="utf-8") as f:
        return {int(r["class_id"]): r["label"] for r in csv.DictReader(f)}


def model_names(class_list):
    """Names for all NC model outputs. Unused Round 2 slots get placeholder names."""
    return {i: class_list.get(i, f"r2_slot_{i}") for i in range(NC)}


def seed_everything(seed=0):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def deterministic_inference():
    """Settings that make GPU inference repeatable (needed for checkpoint verification)."""
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
