# YOLO-AGCL

YOLO-AGCL extends YOLOv8n with a Quality-Guided Deformable Bottleneck (QGDB), Grouped Semantic Multi-Scale Fusion (GSMSF), and Quality-Aware Supervised Contrastive Learning (QA-SupCon).

Install the package with `python -m pip install -e .`. Set `path` in `data/teacher_behavior.yaml` to the dataset root containing `images/train`, `images/val`, `labels/train`, and `labels/val`. Supply the pretrained YOLOv8n weights separately.

```bash
python train.py --variant full --weights yolov8n.pt --data data/teacher_behavior.yaml
python val.py --weights runs/train/full/weights/best.pt --data data/teacher_behavior.yaml
```

The training variants are `baseline`, `qgdb`, `gsmsf`, `qa-supcon`, `qgdb-gsmsf`, `qgdb-qa-supcon`, `gsmsf-qa-supcon`, and `full`. QA-SupCon is enabled per variant, so variants with the same architecture share a model YAML.

| Component | Source |
| --- | --- |
| Model architectures | `ultralytics/cfg/models/v8/` |
| QGDB and deformable sampling | `ultralytics/nn/modules/block.py` |
| GSMSF | `ultralytics/nn/modules/conv.py` |
| QA-SupCon projection and loss | `ultralytics/nn/modules/head.py`, `ultralytics/utils/qa_supcon.py` |
| Detection and contrastive loss integration | `ultralytics/utils/loss.py` |

Distributed under AGPL-3.0. See `LICENSE` for terms. The project includes code derived from Ultralytics.
