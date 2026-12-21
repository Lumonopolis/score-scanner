---
title: Score Scanner
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
python_version: "3.12"
license: apache-2.0
short_description: "Practice your choir part from a photo or PDF of the score"
models:
  - kobimusic/copista-28m
  - kobimusic/copista-2m
  - gregology/sheet-music-scanner
tags:
  - sheet-music
  - optical-music-recognition
  - choir
  - musicxml
---

# Score Scanner

Upload a PDF or phone photos of a choir or piano-vocal score to play parts in the browser and export MusicXML, MIDI, or MP3. Apache-2.0, no account required.

- Splits closed-score SATB hymnals, open scores, SATB/TTBB with piano/organ, and unison with accompaniment. Joins multi-page PDFs and multi-photo uploads.
- Browser player: your part alone on a phone or the full score with your part in front, part mix (everyone, my part louder, solo, without my part), Choir or Piano sound, starting-note cue, count-in, metronome, tempo, bar loop, +/-6 semitone transposition, and local mic pitch check.
- Bars with duration errors or engine disagreements are tinted. Tap a bar to compare the scanned crop with the engraved bar and edit notes in place.
- Export MusicXML, MIDI, single-mix MP3, a per-voice rehearsal ZIP, or a `#score=` practice link. Open existing `.musicxml` files locally without uploading.

Source code and benchmarks: [github.com/Lumonopolis/score-scanner](https://github.com/Lumonopolis/score-scanner).

Uploaded files are deleted within 35 minutes. Uses `copista` (Apache-2.0), `sheet-music-scanner` (MIT), Verovio (LGPL-3.0), `spessasynth` (Apache-2.0), and `lamejs` (LGPL-3.0).
