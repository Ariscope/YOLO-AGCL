# YOLO-AGCL

YOLO-AGCL is a classroom behavior detector built on YOLOv8n. It combines a
Quality-Guided Deformable Bottleneck (QGDB), Grouped Semantic Multi-Scale
Fusion (GSMSF), and Quality-Aware Supervised Contrastive Learning (QA-SupCon).

## Modules

| Paper module | Code |
|---|---|
| QGDB | `QGDBBottleneck`, `C2f_QGDB`, `QGDBDeformConv` |
| GSMSF | `GSMSF` |
| QA-SupCon | `QASupConLoss`, `Detect.qa_supcon_projectors` |
| Spatial quality map | `QualityContextAttention`, `QualityContext` |

The model configuration is:

```text
ultralytics/cfg/models/v8/yolov8-AGCL.yaml
```

## Installation

Python 3.9 or newer and a CUDA-capable PyTorch installation are recommended.

```bash
pip install -r requirements.txt
pip install -e .
```

## Dataset layout

Place the dataset next to the project or update the paths in `data/*.yaml`:

```text
datasets/
└── SCB5_Teacher_Behavior_Stand_BlackBoard_Screen/
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

## Training

Download `yolov8n.pt` separately, then run:

```bash
python train.py \
  --weights yolov8n.pt \
  --data data/teacher_behavior.yaml \
  --epochs 100 \
  --batch 16 \
  --imgsz 640 \
  --device 0
```

The default optimizer configuration is SGD with an initial learning rate of
`0.01` and momentum `0.9`.

QA-SupCon can be disabled for ablation studies:

```bash
python train.py --weights yolov8n.pt --no-qa-supcon
```

The deformable convolution backend can be selected with:

```bash
python train.py --dcn-backend auto
python train.py --dcn-backend torchvision
python train.py --dcn-backend pure
```

`auto` uses the torchvision implementation when available and falls back to the
PyTorch implementation.

## Validation

```bash
python val.py --weights runs/train/yolo-agcl/weights/best.pt --data data/teacher_behavior.yaml
```

## Project structure

```text
data/                                   dataset configuration templates
ultralytics/cfg/models/v8/               model configuration
ultralytics/nn/modules/block.py          QGDB implementation
ultralytics/nn/modules/conv.py           GSMSF implementation
ultralytics/nn/modules/head.py           QA-SupCon projection head
ultralytics/utils/qa_supcon.py           QA-SupCon loss
ultralytics/utils/loss.py                detection and contrastive loss integration
train.py                                 training entry point
val.py                                   validation entry point
```

## License

This project is distributed under the AGPL-3.0 license. It contains code derived
from Ultralytics YOLOv8.
