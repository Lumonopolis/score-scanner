# Third-party files served to the browser

| File | What | Licence |
|---|---|---|
| verovio-toolkit-wasm.js | Verovio 6.4.1 (notation rendering, MIDI, timemap), unchanged | LGPL-3.0-only, https://github.com/rism-digital/verovio |
| audio-engine.js | One esbuild bundle (`tools/player_assets/build.sh`) of: spessasynth_lib 4.4.10 and spessasynth_core 4.4.12 (SoundFont synthesiser, sequencer); their dependencies fflate 0.8.3 and stb-vorbis (npm); @breezystack/lamejs 1.2.7 (MP3 encoder) | spessasynth, stb-vorbis: Apache-2.0; fflate: MIT; lamejs: LGPL-3.0 |
| spessasynth_processor.min.js | spessasynth_lib 4.4.10's audio worklet, unchanged (its OpenMPT-derived code keeps its BSD notice in the file) | Apache-2.0; BSD-3-Clause (OpenMPT) |
| choir-piano.sf3 | FluidR3_GM (Frank Wen), cut down to Acoustic Grand, Voice Oohs, Woodblock, and Standard drum Hi/Lo Woodblock (keys 76–77), Ogg-Vorbis Q=5 compressed (~1.4 MB) by `tools/player_assets/build.sh` | MIT (text in `soundfonts/LICENSES.md`) |
| instruments.sf3 | FluidR3_GM (Frank Wen), cut down to Violin, Viola, Cello, Contrabass, Trumpet, Oboe, Clarinet, and Flute, Ogg-Vorbis Q=5 compressed (~2.6 MB), loaded lazily only for instrumental scores | MIT (text in `soundfonts/LICENSES.md`) |

LGPL-3.0 (Verovio, lamejs): licence texts in `LICENSES/LGPL-3.0.txt` and `LICENSES/GPL-3.0.txt` of the app directory. Verovio is a separate file
and can be replaced as it is. lamejs is bundled into `audio-engine.js`: to use a modified lamejs, change `tools/player_assets/package.json` (or
its `node_modules`) and run `tools/player_assets/build.sh`, which rebuilds the bundle from `tools/player_assets/audio-entry.js`.

fflate 0.8.3, bundled into `audio-engine.js`:

```
MIT License

Copyright (c) 2026 Arjun Barrett

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
