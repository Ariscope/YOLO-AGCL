import argparse
import os

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO-AGCL")
    parser.add_argument("--model", default="ultralytics/cfg/models/v8/yolov8-AGCL.yaml")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--data", default="data/teacher_behavior.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="yolo-agcl")
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--qa-supcon", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dcn-backend", choices=("auto", "torchvision", "pure"), default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["YOLO_QA_SUPCON"] = "1" if args.qa_supcon else "0"
    os.environ["YOLO_DCN_BACKEND"] = args.dcn_backend

    model = YOLO(args.model)
    if args.weights and args.weights.lower() != "none":
        model.load(args.weights)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        optimizer="SGD",
        lr0=args.lr0,
        momentum=0.9,
    )


if __name__ == "__main__":
    main()
