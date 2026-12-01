# 🚸 Traffic Sign Detection (YOLOv8, day & night)

![YOLOv8](https://img.shields.io/badge/YOLOv8n-Ultralytics-111F68)
![mAP50](https://img.shields.io/badge/test%20mAP%4050-0.840-brightgreen)
![Model size](https://img.shields.io/badge/model-6%20MB-blue)

A lightweight **road traffic-sign detector** for dashcam and street footage, in daylight and at night. YOLOv8n (COCO-pretrained) is fine-tuned on a few hundred annotated frames and runs on images, videos or a live webcam.

## Results on the held-out test split

| Metric | Value |
|---|---|
| **mAP@50** | **0.840** |
| mAP@50-95 | 0.597 |
| Precision | 0.897 |
| Recall | 0.778 |
| Test set | 184 images / 225 signs (never seen during training) |
| Training | 30 epochs, 59 min on a laptop CPU, 6 MB model |

All numbers come from [`results/metrics.json`](results/metrics.json), written by `src/train.py`.

**A note on validation vs. test.** Validation mAP@50 reached 0.988, but the validation set is a random 15% of the training frames. Frames from the same video are near-duplicates, so that number is optimistic. The separate test split is the honest estimate, and it is the one reported above.

<p align="center"><img src="results/training_curves.png" width="95%" alt="Training curves"/></p>
<p align="center">
  <img src="results/test_predictions.jpg" width="48%" alt="Test predictions"/>
  <img src="results/pr_curve.png" width="48%" alt="Precision-recall curve"/>
</p>
<p align="center"><sub>Left: predictions on test images (including a night frame). Right: precision-recall curve on the test split.</sub></p>

## Pipeline

1. **`src/prepare_data.py`**: converts the COCO export to YOLO format, keeps only images that exist, and holds out 15% of train as validation (seed 42). The provided test split stays untouched.
2. **`src/train.py`**: fine-tunes `yolov8n.pt` (640 px, batch 16, early-stopping patience 15), then evaluates on the test split and writes the metrics, curves and best weights to `results/`.
3. **`src/predict.py`**: inference on an image, a video or a webcam.

| Split | Images | Boxes |
|---|---|---|
| Train | 685 | 847 |
| Validation | 120 | 144 |
| Test | 184 | 225 |

## Usage

```bash
pip install -r requirements.txt

# inference with the included model (results/traffic_sign_yolov8n.pt)
python src/predict.py --source street.jpg
python src/predict.py --source dashcam.mp4
python src/predict.py --source 0            # webcam

# reproduce
python src/prepare_data.py --coco "path/to/Day and Night Traffic Sign.v3i.coco" --out data/yolo
python src/train.py --data data/yolo/data.yaml --epochs 30 --out results
```

## Dataset

"Day and Night Traffic Sign" (Roboflow Universe export, **CC BY 4.0**), obtained from the [Hugging Face mirror](https://huggingface.co/datasets/yin30lei/day_and_night_traffic_lights). It has one class (traffic sign). The data is not stored in this repo.

## Limitations & next steps

* A single "sign" class: adding sign *types* (warning, speed limit, stop …) would make it useful for driver assistance.
* Recall (0.78) drops on very small, distant signs. Higher input resolution (960 px) or tiled inference would help.
* More diverse footage (other cities and weather) is needed before real-world use.

## Author

**Ahmed Ashraf AbdelTawab**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)

MIT License.
