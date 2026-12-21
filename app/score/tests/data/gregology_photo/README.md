Replay fixtures for the photo merge, from `gregology/sheet-music-scanner-eval` (https://huggingface.co/datasets/gregology/sheet-music-scanner-eval, CC BY 4.0; 114 photos: 81 real photos of 10 string parts, 33 photos of made-up sheets; build with `omr/bench/phonephotos/build.py`).

Per photo `<id>`:
- `.reads.json.gz`: the reader's readings (`sms.SmsBackend.read_images`) of the raw photo (`raw`) and of the page the photo step left (`prepared`)
- `.copista.musicxml.gz`: copista alone; missing where copista produced no score
- `.app.musicxml.gz`, `.app_run.json`: the app as hosted on 2026-11-25 and its reader report

That app read 0.62 % of the notes of the 81 real photos wrong by the position-free share of `phonephotos.report` (BENCHMARKS.md gives the reading-order rate of the current app); a change to the photo merge must not raise it.
