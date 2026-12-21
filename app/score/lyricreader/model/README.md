# Lyric line reader (`lyricreader.onnx`)

Reads one printed lyric line (a crop under a staff) into text with syllable hyphens. Used by `lyricreader/reader.py`; the app falls back to
Tesseract when the file is missing.

| | |
|---|---|
| Model | SVTR text recogniser, 6 layers, width 256, 3.45 M parameters; ONNX, 48 px line height (`lyricreader.json`) |
| Training data | generated lines (random words of the Tesseract dictionaries for English, German, French and Latin, set in open-licence (OFL) book faces, with clean, scan and phone-photo damage) and real engraved lyric lines cut from Mutopia Project pieces (public domain and Creative Commons editions) |
| Held-out result | 97.9 % syllables right on 3,000 development lines; the app's shown lines: `BENCHMARKS.md`, section 3 |
| Licence | Apache-2.0 |

The training code is not part of this repository.
