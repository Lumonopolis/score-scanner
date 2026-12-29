# Score Scanner

Photograph a choir score and practice your part in the browser. Free, no account.

**Try it:** [huggingface.co/spaces/Lumonopolis/score-scanner](https://huggingface.co/spaces/Lumonopolis/score-scanner)

[![Select Alto and loop four bars at 70% speed](app/score/docs/img/rehearsal.webp)](https://lumonopolis.github.io/score-scanner/showcase/)

[Watch the 38-second rehearsal with sound](https://lumonopolis.github.io/score-scanner/showcase/)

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
| 81 real iPhone 16 photos of string-quartet parts (Gregology, also the second engine's test set) | 99.67% of notes right |
| 31 pages of the Sheetly OMR benchmark: clean / as phone photos | 95.8% / 94.5% note F1 |
| 813 printed lyric lines (Mutopia) | 86.2% shown, with 98.32% of their syllables right |

Methods and full tables: [BENCHMARKS.md](app/score/BENCHMARKS.md).

## Privacy and licenses

Uploads are deleted within 35 minutes. Playback, edits and exports run in your browser.

Copyright 2026 Lumonopolis, Apache-2.0. Bundled components keep their own licenses (Apache-2.0, MIT, LGPL-3.0; the lyric word lists GPL, CC BY-SA and MPL): see `app/score/LICENSES/` and the `LICENSES.md` files beside the bundled data.
