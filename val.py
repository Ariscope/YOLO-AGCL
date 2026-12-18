import argparse
import os
from pathlib import Path

from ultralytics import YOLO

DEFAULT_DATA = Path(__file__).resolve().parent / "data/teacher_behavior.yaml"


def main():
    parser = argparse.ArgumentParser(description="Validate a YOLO-AGCL checkpoint.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    os.environ["YOLO_DCN_BACKEND"] = "exact"
    YOLO(str(args.weights.resolve())).val(
        data=str(args.data.resolve()),
        device=args.device,
        workers=args.workers,
        imgsz=args.imgsz,
        batch=args.batch,
        rect=True,
        half=True,
        conf=0.001,
        iou=0.7,
        max_det=300,
        plots=False,
    )


if __name__ == "__main__":
    main()
