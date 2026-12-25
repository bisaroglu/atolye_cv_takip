"""Train the "where is a tool" model on the frames made by scripts/build_yolo_training_set.py.

    python scripts/train_yolo_local.py                                  # from COCO weights
    python scripts/train_yolo_local.py --base models/mta_best.pt --epochs 1 --lr 0.0002   # continue

It finds tools of any kind as one class; models/mta_classifier.pt then tells which tool it is.

Uses the GPU when there is one. On a CPU with bfloat16 support (AVX512-BF16 / AMX) the forward pass
runs in bfloat16, which makes an epoch about 3.5 times shorter.
The result replaces models/mta_best.pt; the previous file is kept as models/mta_best_old.pt.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_CFG_DIR = REPO_ROOT / ".ultralytics"
YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CFG_DIR))

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel

TRAIN_YAML = REPO_ROOT / "configs" / "mta_yolo_train.yaml"
TRAIN_IMAGES = REPO_ROOT / "data" / "mta_yolo_synth" / "images" / "train"
OUT_WEIGHTS = REPO_ROOT / "models" / "mta_best.pt"


def _to_float(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {k: _to_float(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_float(v) for v in value)
    return value


_float32_predict = DetectionModel.predict


def _bf16_predict(self: DetectionModel, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
    """Training forward pass in bfloat16; the loss still sees float32."""
    if not self.training:
        return _float32_predict(self, x, *args, **kwargs)
    with torch.autocast("cpu", torch.bfloat16):
        return _to_float(_float32_predict(self, x.contiguous(memory_format=torch.channels_last), *args, **kwargs))


class _CpuTrainer(DetectionTrainer):
    def get_model(self, *args: Any, **kwargs: Any) -> DetectionModel:
        return super().get_model(*args, **kwargs).to(memory_format=torch.channels_last)


def _cpu_has_bf16() -> bool:
    try:
        return "avx512_bf16" in Path("/proc/cpuinfo").read_text()
    except OSError:
        return False


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="yolo11s.pt", help="weights to start from")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=10, help="number of first layers kept as they are")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)

    if not TRAIN_IMAGES.is_dir():
        print(f"[ERROR] Missing {TRAIN_IMAGES}. Run scripts/build_yolo_training_set.py first.")
        return 1

    on_gpu = torch.cuda.is_available()
    trainer = DetectionTrainer
    if not on_gpu and _cpu_has_bf16():
        trainer, DetectionModel.predict = _CpuTrainer, _bf16_predict
    model = YOLO(args.base)
    model.train(
        trainer=trainer,
        data=str(TRAIN_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        nbs=args.batch,
        device=0 if on_gpu else "cpu",
        workers=args.workers,
        single_cls=True,
        optimizer="AdamW",
        lr0=args.lr,
        lrf=0.03,
        cos_lr=True,
        warmup_epochs=0.3,
        warmup_bias_lr=0.0,  # the default 0.1 is meant for SGD and wrecks the pretrained layers with AdamW
        freeze=args.freeze,
        # The set already contains varied scenes, so only light changes are added on top
        mosaic=0.15,
        close_mosaic=1,
        scale=0.2,
        translate=0.05,
        hsv_h=0.01,
        hsv_s=0.2,
        hsv_v=0.15,
        project=str(REPO_ROOT / "runs" / "mta_yolo"),
        name="mta",
        exist_ok=True,
        plots=False,
    )

    last = REPO_ROOT / "runs" / "mta_yolo" / "mta" / "weights" / "last.pt"
    if not last.is_file():
        print(f"[ERROR] Expected weights not found at: {last}")
        return 1
    if OUT_WEIGHTS.is_file():
        shutil.copy2(OUT_WEIGHTS, OUT_WEIGHTS.with_name("mta_best_old.pt"))
    shutil.copy2(last, OUT_WEIGHTS)
    print(f"[OK] {OUT_WEIGHTS} ({OUT_WEIGHTS.stat().st_size / 1e6:.1f} MB)")
    print("Next: python scripts/train_tool_classifier.py, then python scripts/evaluate_recognition.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
