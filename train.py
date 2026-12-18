import argparse
import os
from pathlib import Path

from ultralytics import YOLO
from ultralytics.nn.modules.block import QualityContext
from ultralytics.utils.torch_utils import init_seeds

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "ultralytics/cfg/models/v8"
DEFAULT_DATA = ROOT / "data/teacher_behavior.yaml"

VARIANTS = {
    "baseline": ("baseline", False),
    "qgdb": ("qgdb", False),
    "gsmsf": ("gsmsf", False),
    "qa-supcon": ("baseline", True),
    "qgdb-gsmsf": ("agcl", False),
    "qgdb-qa-supcon": ("qgdb", True),
    "gsmsf-qa-supcon": ("gsmsf", True),
    "full": ("agcl", True),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLO-AGCL ablation variant.")
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=ROOT / "runs/train")
    parser.add_argument("--name")
    parser.add_argument("--dcn-backend", choices=("exact", "auto", "torchvision", "pure"), default="exact")
    return parser.parse_args()


def main():
    args = parse_args()
    architecture, qa_supcon = VARIANTS[args.variant]
    os.environ["YOLO_QA_SUPCON"] = str(int(qa_supcon))
    os.environ["YOLO_DCN_BACKEND"] = args.dcn_backend

    init_seeds(args.seed, deterministic=True)
    model = YOLO(str(MODEL_DIR / f"yolov8n-{architecture}.yaml"))
    if args.weights.lower() != "none":
        model.load(args.weights)
    model.add_callback("on_train_start", lambda trainer: QualityContext.get_and_clear())
    model.train(
        data=str(args.data.resolve()),
        project=str(args.project.resolve()),
        name=args.name or args.variant,
        device=args.device,
        workers=args.workers,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        optimizer="SGD",
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        cos_lr=False,
        amp=True,
        seed=args.seed,
        deterministic=True,
        exist_ok=False,
        save_period=1,
    )


if __name__ == "__main__":
    main()
