"""scorescan: phone photo / PDF of a choir or piano-vocal score -> editable MusicXML + rehearsal tracks."""
import os

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")   # ONNX Runtime 1.32 ships Microsoft 1DS telemetry; off before its first import
__version__ = "0.1.0"
