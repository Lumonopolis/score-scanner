#!/usr/bin/env bash
# Assemble the flat Gradio-SDK Space repo (ZeroGPU) in $1 (default ./space_gpu_repo) from app/score.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; SC="$HERE/.."; OUT="${1:-space_gpu_repo}"
rm -rf "$OUT"; mkdir -p "$OUT/static" "$OUT/tests/data" "$OUT/soundfonts"
cp "$SC/space_gpu/app.py" "$SC/space_gpu/requirements.txt" "$SC/space_gpu/packages.txt" "$SC/space_gpu/README.md" "$OUT/"
cp "$SC/app.py" "$OUT/scorescan_app.py"; perl -pi -e 's/^import app  # noqa/import scorescan_app as app  # noqa/' "$OUT/app.py"
cp -r "$SC/scorescan" "$OUT/"; cp -r "$SC/static/score_player" "$OUT/static/"
mkdir -p "$OUT/lyricreader" && cp "$SC"/lyricreader/*.py "$OUT/lyricreader/" && { [ -d "$SC/lyricreader/model" ] && cp -r "$SC/lyricreader/model" "$OUT/lyricreader/" || echo "no trained lyric model: lyrics are read with Tesseract"; }
printf '%s filter=lfs diff=lfs merge=lfs -text\n' "*.jpg" "*.png" "*.sf2" "*.sf3" "*.onnx" "*.wasm" "*.npz" "*.gz" "static/score_player/vendor/*.js" > "$OUT/.gitattributes"
cp -r "$SC/tests/data/satb" "$OUT/tests/data/"; cp "$SC/soundfonts/LICENSES.md" "$OUT/soundfonts/"; cp -r "$SC/LICENSES" "$OUT/"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
echo "Space repo in $OUT (sdk: gradio). Push: git -C $OUT init && git remote add space https://huggingface.co/spaces/<owner>/<name> && git add -A && git commit -m init && git push space HEAD:main"
