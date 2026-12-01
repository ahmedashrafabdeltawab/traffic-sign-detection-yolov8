"""Detect traffic signs in an image, a video file or a webcam stream.

usage: python src/predict.py --source street.jpg
       python src/predict.py --source dashcam.mp4
       python src/predict.py --source 0          # webcam
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parents[1] / "results" / "traffic_sign_yolov8n.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    YOLO(WEIGHTS).predict(source=source, conf=args.conf, save=True, show=isinstance(source, int))


if __name__ == "__main__":
    main()
