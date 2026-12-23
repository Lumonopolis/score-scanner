# Running, testing and deploying Score Scanner

All commands run from `app/score` unless a step says otherwise. Linux (Debian/Ubuntu) and macOS work; a GPU is optional.

## 1. System packages

```bash
sudo apt-get install -y fluidsynth fluid-soundfont-gm ffmpeg git \
    tesseract-ocr tesseract-ocr-eng tesseract-ocr-deu tesseract-ocr-fra tesseract-ocr-lat tesseract-ocr-fin
```
macOS: `brew install fluid-synth ffmpeg tesseract tesseract-lang`.

## 2. App environment (Python 3.12)

```bash
cd app/score
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## 3. Recognition engines

Each engine has its own environment because they need different `torch` and `transformers` versions. The app starts them as
separate processes. The engine versions are pinned in `scorescan/pins.py`: the copista code, the copista weights and the
sheet-music-scanner weights are fetched at fixed commits.

copista (Apache-2.0; reads the page, required):
```bash
uv venv --python 3.12 envs/copista
uv pip install --python envs/copista/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match -r ../../omr/baselines/envs/requirements-copista.txt
envs/copista/bin/python -c "from scorescan import pins; print(pins.ensure_copista('third_party/copisteria'))"
uv pip install --python envs/copista/bin/python --no-deps -e third_party/copisteria
export COPISTERIA_DIR=$PWD/third_party/copisteria COPISTA_PYTHON=$PWD/envs/copista/bin/python
```

sheet-music-scanner reader (MIT; second reader, used for each staff and for phone photos):
```bash
uv venv --python 3.12 envs/sms
uv pip install --python envs/sms/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match -r requirements-sms.txt music21==9.9.1
export SMS_PYTHON=$PWD/envs/sms/bin/python
```

homr (AGPL-3.0; optional cross-check, runs only as a separate process):
```bash
uv venv --python 3.12 envs/homr
uv pip install --python envs/homr/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match -r ../../omr/baselines/envs/requirements-homr.txt
export HOMR_PYTHON=$PWD/envs/homr/bin/python
```

The engine wrappers are read from `omr/baselines/wrappers`. Set `SCORESCAN_WRAPPERS` to use another directory.

## 4. Run the app

```bash
python app.py        # http://127.0.0.1:7860
```

| Variable | Use |
|---|---|
| `SCORESCAN_DEVICE` | `cuda` or `cpu` for the readers (default: automatic) |
| `SCORESCAN_SOUNDFONT` | SoundFont for the server-side MP3 export (default: the system FluidR3) |
| `TESSDATA_PREFIX` | Tesseract language packs, when they are not in the default place |
| `GRADIO_SERVER_NAME`, `PORT` | `0.0.0.0` and a port to serve on a network |

## 5. Tests

```bash
pip install -r requirements-test.txt && python -m playwright install chromium webkit
python -m pytest tests -q
docker build -f tests/Dockerfile.debian -t scorescan-tests . && docker run --rm -v "$PWD/../..":/repo:ro -w /repo/app/score scorescan-tests python -m pytest tests -q -p no:cacheprovider --ignore=tests/ui   # the same tests on Debian, as on the Space
```
Tests that need an engine are skipped, with the reason, when `COPISTERIA_DIR`, `COPISTA_PYTHON` or `SMS_PYTHON` is not set.
The browser tests (`tests/ui`) start the app with a stand-in engine. `python tests/ui/run_flows.py mobile desktop` runs the
scripted phone and desktop flows of `tests/ui/flows/` against the app with the engines of section 3.

## 6. Hugging Face Space (ZeroGPU)

```bash
space/build_gpu_space_repo.sh /tmp/score-scanner-space
```
Create a Space with the Gradio SDK and ZeroGPU hardware, and push the folder to it. At start-up the Space fetches the pinned
engines (`scorescan/pins.py`) and writes one log line with their versions. `space_gpu/README.md` is the Space card.

## 7. Benchmarks

`BENCHMARKS.md` gives the results and the method of each benchmark.

Sheetly photo31 (CC BY 4.0; the photos, the ground truth and the scorer are public downloads):
```bash
mkdir -p /tmp/sheetly && cd /tmp/sheetly
curl -sSLO https://www.trysheetly.com/benchmark/sheetly-benchmark-pages.zip && unzip -q -o sheetly-benchmark-pages.zip -d pages
curl -sSLO https://www.trysheetly.com/benchmark/sheetly-omr-benchmark.zip && unzip -q -o sheetly-omr-benchmark.zip -d omr
cd -
# the app, through the scan API of a running copy (local or a Space), scored with the benchmark's own score.py
python tools/sheetly_live.py http://127.0.0.1:7860 /tmp/sheetly/pages /tmp/sheetly/omr/bundle /tmp/sheetly/live
# the photo merge replayed on the stored readings in tests/data/sheetly_photo (no engine needed)
python tools/replay_photo_merge.py score --fixtures tests/data/sheetly_photo --photos /tmp/sheetly/pages --bundle /tmp/sheetly/omr/bundle
```

Scorers of the other benchmarks:
- Choral PDFs: `omr/bench/cpdl/score.py` (wrong notes per voice per page, convention-aware) and `omr/bench/cpdl/evaluate.py`.
  The 531 CPDL pages are an evaluation copy and are not redistributed (CPDL's robots.txt asks that its content is not used for training).
- Phone photos (`gregology/sheet-music-scanner-eval`, CC BY 4.0): `omr/bench/phonephotos/build.py` downloads the photos and
  writes the manifest; `tools/replay_photo_merge.py write` and `omr/bench/phonephotos/report.py` (reading-order note error,
  `seqscore.py`) give the table. Run the `omr/bench` modules from `omr/bench` (`python -m phonephotos.build --out DIR`).
