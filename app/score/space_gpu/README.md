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

Photograph a choir score and practice your part in the browser. No account.

- Reads a PDF or phone photos (up to 40 pages) of a printed choir score, with or without piano, and its lyrics. About 10 seconds a page.
- Plays any part: louder, alone or left out, slower, looped, transposed.
- Tints the bars it is unsure of. Tap one to compare it with your page and fix it.
- Exports MusicXML, MIDI, MP3, an MP3 per part, and links that open the score with your fixes.

[Watch a 38-second rehearsal](https://lumonopolis.github.io/score-scanner/showcase/)

Handwritten scores are not supported. Uploads are deleted within 35 minutes. Code, benchmarks and licenses: [github.com/Lumonopolis/score-scanner](https://github.com/Lumonopolis/score-scanner).
