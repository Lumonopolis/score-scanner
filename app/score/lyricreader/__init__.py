"""Trained lyric line reader: fast line renderer (training data), CRNN / SVTR-tiny CTC recogniser, ONNX runtime reader."""
import os

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")   # ONNX Runtime 1.32 ships Microsoft 1DS telemetry; off before its first import
