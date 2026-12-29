# Soundfont and audio tools: licences

| Component | Licence | How it is used |
|---|---|---|
| **FluidR3_GM.sf2** (Frank Wen, 2000-2008; Debian package `fluid-soundfont-gm` 3.1-5.3, 148 MB) | **MIT**, per the author's README: "I hereby release Fluid under the MIT license" (full text below) | General MIDI soundfont for all rehearsal tracks. **Not committed** (size); installed with `apt install fluid-soundfont-gm` or fetched into `soundfonts/` and named in `SCORESCAN_SOUNDFONT`. |
| **choir-piano.sf3** & **instruments.sf3** (`static/score_player/vendor`) | derived from FluidR3_GM (Ogg-Vorbis Q=5): core `choir-piano.sf3` (1.41 MB: Acoustic Grand, Voice Oohs, Woodblock, Standard drum Hi/Lo Woodblock 76–77) + lazy-loaded `instruments.sf3` (2.64 MB: Violin, Viola, Cello, Contrabass, Trumpet, Oboe, Clarinet, Flute); MIT, same notice | Browser playback (synthesised by spessasynth, Apache-2.0). Rebuild: `tools/player_assets/build.sh`. Other browser libraries: `static/score_player/vendor/LICENSES.md` |
| FluidSynth | LGPL-2.1+ | Called as a separate command-line process (`fluidsynth -F`), not linked. |
| ffmpeg / libmp3lame | LGPL-2.1+ / LGPL | Separate process, MIDI-rendered WAV to MP3. |
| Verovio (JS toolkit in the browser; the Python wheel is no longer used by the app) | LGPL-3.0 | Score rendering, MIDI and time map. |
| Tesseract + language packs | Apache-2.0 | Lyric OCR. |

Generated audio is rendered from the user's own score; the soundfont licence imposes no condition on it beyond keeping the
notice if the soundfont itself is redistributed.

## FluidR3_GM licence text (from /usr/share/doc/fluid-soundfont-gm/copyright)

Copyright (c) 2000-2002, 2008 Frank Wen

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Contributors credited by the author: Suren M. Seron, Scott Hanan, Steve Aupperle, Chris Gillman, Alex Taubr, Chris Prola,
Andrew Klenk, Winfried Hubbe, Dylan, Tim, Gort, Uros Katic, Ethan Winer.
