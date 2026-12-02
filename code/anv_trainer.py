"""Trainer: Ultralytics' AMP self-check off (it downloads pretrained weights), plus an optional row lock for stage 2.

Row lock (env ANV_TRAIN_ROWS="30-39,50"): everything is frozen except the final class conv of the Detect head,
and inside it only the listed class rows learn. Every other class keeps exactly the stage 1 outputs.
"""
import os

import torch
import ultralytics.engine.trainer as _trainer_mod
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.head import Detect
from ultralytics.utils.torch_utils import unwrap_model

DETECT = 28


def _no_download_amp_check(model):
    return True


# ye check pretrained model download karta hai, rules ke against. band.
_trainer_mod.check_amp = _no_download_amp_check


def parse_rows(s):
    """'30-39,50' -> [30, ..., 39, 50]"""
    rows = []
    for part in s.split(","):
        lo, _, hi = part.strip().partition("-")
        rows += range(int(lo), int(hi or lo) + 1)
    return rows


class AnvTrainer(DetectionTrainer):
    def _setup_train(self):
        rows = os.environ.get("ANV_TRAIN_ROWS", "")
        self._lock = None
        if rows:
            # head ke andar bhi sab jaam, sirf last class conv khula
            self.args.freeze = [*range(DETECT), *(f"{DETECT}.cv2.{i}" for i in range(8)),
                                *(f"{DETECT}.cv3.{i}.{j}" for i in range(8) for j in (0, 1))]
        super()._setup_train()
        if rows:
            self._lock_rows(parse_rows(rows))

    def _lock_rows(self, train_rows):
        det = unwrap_model(self.model).model[DETECT]
        assert isinstance(det, Detect), f"layer {DETECT} is {type(det).__name__}, not Detect"
        mask = torch.zeros(det.nc, device=self.device)
        mask[train_rows] = 1
        self._keep = mask == 0
        self._lock = []
        for seq in det.cv3:
            c = seq[-1]
            c.weight.register_hook(lambda g, m=mask: g * m.view(-1, 1, 1, 1).to(g.dtype))
            c.bias.register_hook(lambda g, m=mask: g * m.to(g.dtype))
            self._lock.append((c, c.weight.detach().clone(), c.bias.detach().clone()))

    def optimizer_step(self):
        if not getattr(self, "_lock", None):
            return super().optimizer_step()
        ema, self.ema = self.ema, None
        super().optimizer_step()
        self.ema = ema
        # weight decay bhi purani rows hilata hai, isliye wapas chipka do (EMA se pehle)
        with torch.no_grad():
            for c, w, b in self._lock:
                c.weight[self._keep] = w[self._keep]
                c.bias[self._keep] = b[self._keep]
        if self.ema:
            self.ema.update(self.model)
