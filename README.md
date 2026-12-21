# Score Scanner

Upload a PDF or phone photos of a choir or piano-vocal score to rehearse your part in the browser and export MusicXML, MIDI, or MP3. Apache-2.0, no account needed.

**Try it:** [huggingface.co/spaces/Lumonopolis/score-scanner](https://huggingface.co/spaces/Lumonopolis/score-scanner)

<p align="center">
  <img src="app/score/docs/img/mobile-player.png" alt="Phone: the alto line alone with its words, and the playback bar" width="260" />
  &nbsp;&nbsp;
  <img src="app/score/docs/img/mobile-bar-fix.png" alt="Bar editor comparing scanned page crop with engraved bar" width="260" />
</p>

<p align="center">
  <img src="app/score/docs/img/desktop-practice.png" alt="Desktop: the full score with the alto in front, and the practice panel" width="760" />
</p>

## Features

- Splits closed-score hymnals (S+A treble, T+B bass), open scores (SATB / SSAATTBB), SATB or TTBB with piano/organ, and unison with accompaniment. Joins multi-page PDFs and multi-photo uploads.
- Reads printed lyrics (measured in English, German, Latin, and French). Low-confidence lines are hidden and marked `"words left out"`.
- Part view: a phone shows your part alone, 2-3 bars to a line with its words; one tap switches to the full score with your part in front.
- In-browser playback (Verovio + WebAudio SoundFont): part mix (everyone, my part louder, solo, without my part), Choir / My part piano / All piano sound modes, starting-note cue, count-in, metronome, tempo, bar loop, live +/-6 semitone transposition, and opt-in local mic pitch check.
- Bars with duration errors or engine disagreements are tinted. Tap a bar to view the scanned page crop beside the engraved bar, edit pitch, accidental, or duration, and replay immediately.
- Exports: MusicXML, MIDI, single-mix MP3, client-side ZIP with per-voice rehearsal MP3s plus MusicXML, and `#score=` practice links that include bar edits. Existing `.musicxml` files can be opened locally in the browser without uploading.

## Benchmarks

Failed or refused pages count all reference notes as wrong. Full tables and methods are in [`BENCHMARKS.md`](app/score/BENCHMARKS.md).

- 531 Wayback CPDL choral PDF pages: 94.3% pooled note accuracy (median 1 wrong note per voice per page, p90 5; open score 96.5%; choir + keyboard 94.6%, median 0; open-score MuseScore 98.5%, Sibelius 98.5%, Finale 97.8%, Capella 97.5%).
- 81 real iPhone 16 photos (Gregology): 99.67% note accuracy (0.33% wrong across flat, shadow, angle, curve, and stand lighting).
- 31 pages of the Sheetly benchmark: 95.8% on clean renders and 94.5% on simulated phone photos (mean strict note F1; median 98.3% on photos).
- 813 real-print lyric lines (Mutopia): 84.0% shown at 98.87% syllable accuracy (99.60% on unmarked syllables).

## Run locally

```bash
# Debian/Ubuntu system packages
sudo apt-get install -y git fluidsynth fluid-soundfont-gm ffmpeg \
    tesseract-ocr tesseract-ocr-eng tesseract-ocr-deu tesseract-ocr-fra tesseract-ocr-lat tesseract-ocr-fin

# Python 3.12 app environment
cd app/score
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python app.py   # http://127.0.0.1:7860
```

Engine setup (`copista`, `sheet-music-scanner`), tests, and Hugging Face Space build instructions are in [`RUN.md`](app/score/RUN.md).

## Privacy and licenses

- Hosted Space deletes uploaded files and generated outputs within 35 minutes. Local MusicXML playback, transposition, pitch checks, bar edits, and MP3/ZIP exports run in the browser.
- Copyright 2026 Lumonopolis, Apache-2.0. Third-party components: `copista` (Apache-2.0), `sheet-music-scanner` (MIT), Verovio (LGPL-3.0), `spessasynth` (Apache-2.0), `lamejs` (LGPL-3.0), `fflate` (MIT), `FluidR3` (MIT). The lyric check's word lists keep their sources' licences (GPL-2+, GPL-3+, CC BY-SA 4.0, MPL-2.0; `app/score/scorescan/data/wordlists/LICENSES.md`). Licence texts and notices: `app/score/LICENSES/`, `app/score/static/score_player/vendor/LICENSES.md`. Optional `homr` cross-check runs only as an external AGPL-3.0 subprocess.
