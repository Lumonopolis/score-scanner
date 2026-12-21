Replay fixtures for the photo merge, from the Sheetly OMR benchmark (https://github.com/loveranmar/omr-benchmark, CC BY 4.0): the 31 pages of suite `photo31` (page one, simulated phone photos at severity "moderate"). Images: https://www.trysheetly.com/benchmark/sheetly-benchmark-pages.zip (`NN-<slug>--photo.jpg`); ground truth and scorer: https://www.trysheetly.com/benchmark/sheetly-omr-benchmark.zip (`bundle/photo31/ground-truth/<slug>.musicxml`, `bundle/score.py`).

Per photo `photo__<slug>`:
- `.reads.json.gz`: the reader's readings (`sms.SmsBackend.read_images`) of the raw photo (`raw`) and of the page the photo step left (`prepared`)
- `.copista.musicxml.gz`: copista alone on the same upload
- `.app.musicxml.gz`, `.app_run.json`: the app as hosted on 2026-11-25 and its reader report
- `strict_f1_page1.json`: strict note F1 per piece (benchmark scorer, page one) for the app as hosted on 2026-11-25 (`hosted-2026-11-25`, the replay's baseline; BENCHMARKS.md has the current app), Sheetly and Audiveris 5.11, suites clean31 and photo31
