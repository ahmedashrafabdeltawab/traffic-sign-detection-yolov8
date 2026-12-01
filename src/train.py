"""Fine-tune YOLOv8n (COCO-pretrained) for single-class traffic-sign detection and evaluate on the test split.

usage: python src/train.py --data data/yolo/data.yaml --epochs 30 --out results
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="results")
    ap.add_argument("--weights", help="skip training and evaluate these weights")
    ap.add_argument("--train-minutes", type=float, help="recorded training time when using --weights")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.weights:  # evaluate an already-trained model, skip training
        best, train_minutes = Path(args.weights), args.train_minutes
        train_dir = best.parents[1]
    else:
        model = YOLO("yolov8n.pt")
        t0 = time.time()
        model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=16, device="cpu", workers=4,
                    seed=42, patience=15, project="runs", name="traffic_sign", exist_ok=True, plots=True, verbose=False)
        train_minutes = round((time.time() - t0) / 60, 1)
        train_dir = Path(model.trainer.save_dir)  # ultralytics may nest this under runs/detect/
        best = train_dir / "weights" / "best.pt"

    test = YOLO(best).val(data=args.data, split="test", imgsz=args.imgsz, device="cpu", plots=True,
                          project="runs", name="traffic_sign_test", exist_ok=True)
    test_dir = Path(test.save_dir)
    metrics = {
        "model": "YOLOv8n fine-tuned from COCO weights",
        "test_split": "provided test split (held out from training)",
        "test_mAP50": round(float(test.box.map50), 4),
        "test_mAP50_95": round(float(test.box.map), 4),
        "test_precision": round(float(test.box.mp), 4),
        "test_recall": round(float(test.box.mr), 4),
        "epochs": args.epochs, "imgsz": args.imgsz, "train_minutes_cpu": train_minutes,
        "split_stats": json.loads(Path(args.data).with_name("split_stats.json").read_text()),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    shutil.copy2(best, out / "traffic_sign_yolov8n.pt")
    for src, dst in [(train_dir / "results.png", "training_curves.png"),
                     (test_dir / "BoxPR_curve.png", "pr_curve.png"),
                     (test_dir / "val_batch0_pred.jpg", "test_predictions.jpg"),
                     (test_dir / "val_batch0_labels.jpg", "test_ground_truth.jpg")]:
        if Path(src).exists():
            shutil.copy2(src, out / dst)


if __name__ == "__main__":
    main()
