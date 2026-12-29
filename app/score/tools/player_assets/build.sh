#!/usr/bin/env bash
# Rebuild static/score_player/vendor from npm packages (pinned in package.json) and the system FluidR3_GM soundfont.
#   tools/player_assets/build.sh [path/to/FluidR3_GM.sf2]      (needs node >= 20, npm, ffmpeg with libvorbis)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT="$HERE/../../static/score_player/vendor"
SF2="${1:-/usr/share/sounds/sf2/FluidR3_GM.sf2}"
cd "$HERE"; npm install --no-audit --no-fund >/dev/null
mkdir -p "$OUT"
npx esbuild audio-entry.js --bundle --format=esm --minify --target=es2022 --outfile="$OUT/audio-engine.js" --legal-comments=none
cp node_modules/spessasynth_lib/dist/spessasynth_processor.min.js "$OUT/"
cp node_modules/verovio/dist/verovio-toolkit-wasm.js "$OUT/"
node build_soundfont.mjs "$SF2" "$OUT/choir-piano.sf3" 5 core
node build_soundfont.mjs "$SF2" "$OUT/instruments.sf3" 5 instruments
ls -la "$OUT"
