# Score Scanner

Photograph a choir score and practice your part in the browser. Free, no account.

**Try it:** [huggingface.co/spaces/Lumonopolis/score-scanner](https://huggingface.co/spaces/Lumonopolis/score-scanner)

<p align="center">
  <img src="app/score/docs/img/mobile-player.png" alt="Phone: the alto part with its words, and the playback bar" width="260" />
  &nbsp;&nbsp;
  <img src="app/score/docs/img/mobile-bar-fix.png" alt="A tinted bar: your page above what was read, and the note editor" width="260" />
</p>

<p align="center">
  <img src="app/score/docs/img/desktop-practice.png" alt="Desktop: the full score with the alto in front, and the practice controls" width="760" />
</p>

## What it does

- Reads a PDF or phone photos (JPG, PNG, WebP or TIFF; up to 40 pages) of a printed choir score: SATB, TTBB, SSAATTBB or unison, with or without piano. About 10 seconds a page.
- Reads the lyrics in English, German, Latin and French.
- Plays any part: louder, alone or left out, slower, looped, transposed.
- Tints the bars it is unsure of. Tap one to compare it with your page and fix it.
- Exports MusicXML, MIDI, MP3, an MP3 per part, and links that open the score with your fixes.

Handwritten scores are not supported. To run it yourself, see [RUN.md](app/score/RUN.md).

## Accuracy

| Test set | Result |
|---|---|
| 531 choral PDF pages (CPDL) | 94.3% of notes right |
| 81 iPhone photos (Gregology; also the second engine's test set) | 99.7% of notes right |
| 31 pages of the Sheetly OMR benchmark: clean / as phone photos | 95.8% / 94.5% note F1 |
| 813 printed lyric lines (Mutopia) | 86% shown, with 98.3% of their syllables right |

Methods and full tables: [BENCHMARKS.md](app/score/BENCHMARKS.md).

## Privacy and licenses

Uploads are deleted within 35 minutes. Playback, edits and exports run in your browser.

Copyright 2026 Lumonopolis, Apache-2.0. Bundled components keep their own licenses (Apache-2.0, MIT, LGPL-3.0; the lyric word lists GPL, CC BY-SA and MPL): see `app/score/LICENSES/` and the `LICENSES.md` files beside the bundled data.
