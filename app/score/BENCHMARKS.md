# Benchmarks

Failed or refused pages count every ground-truth note as wrong.

## 1. Real-print choral PDFs (531 Wayback CPDL pages)

531 public-domain choral PDF pages from the Wayback Machine mirror of CPDL. Two transposed pages of `cpdl-c86833e0` are excluded because the PDF is a whole tone from the reference MusicXML. Scored with `omr/bench/cpdl/score.py` on written pitches using shift-aware voice pairing and convention-aware matching (treble-8vb tenor octaves, enharmonic spellings, and pickups accepted). Zero crashes or timeouts.

| Layout slice | Pages | Voices | Pooled note accuracy | Median wrong / voice / page | p90 wrong / voice / page | Zero-error voices |
|---|---:|---:|---:|---:|---:|---:|
| Open score (1 staff / voice) | 204 | 958 | 96.5% (95.3% p1, 97.0% p2+) | 1 | 4 | 44.6% |
| Choir + keyboard (SATB / TTBB + piano/organ) | 197 | 761 | 94.6% | 0 | 3 | 64.3% |
| Unison + keyboard | 36 | 39 | 92.7% | 1 | 8 | 38.5% |
| Closed score SATB (hymnal, 2 staves / 4 voices) | 94 | 434 | 89.6% | 2 | 14 | 26.7% |
| **All 531 pages** | **531** | **2,192** | **94.3%** | **1** | **5** | **47.8%** |

Pooled note accuracy by engraver across all 531 pages (open-score 204-page accuracy in parentheses):
- Capella (72 pages): 97.0% (97.5%)
- Sibelius (151 pages): 95.8% (98.5%)
- LilyPond (97 pages): 93.5% (94.2%; 95.3% on open-score pages 2+. Masking detached left-margin mensural incipit stubs raised the 24 affected first pages from 81.1% to 92.1% with 0/509 false positives on remaining pages.)
- MuseScore (77 pages): 93.2% (98.5%)
- Finale (108 pages): 92.6% (97.8%)

## 2. Phone photos

### Gregology set (114 iPhone 16 photos, CC BY 4.0)

114 real iPhone 16 photos from `gregology/sheet-music-scanner-eval`. The set was published by the author of sheet-music-scanner, the app's second engine. Headline slice: 81 photos of 10 real OpenScore string parts (13,127 notes). Metric: reading-order note error rate (`omr/bench/phonephotos/seqscore.py`).

| Condition | Photos | Notes | `copista` alone | Score scanner (dual-engine) |
|---|---:|---:|---:|---:|
| Flat | 20 | 3,234 | 17.69% wrong | 0.06% wrong |
| Shadow | 10 | 1,617 | 27.52% wrong | 0.56% wrong |
| Angle | 10 | 1,617 | 53.12% wrong (1 failed) | 1.48% wrong |
| Curve | 21 | 3,425 | 27.53% wrong (1 failed) | 0.12% wrong |
| Curve + shadow | 10 | 1,617 | 41.50% wrong | 0.06% wrong |
| Music stand | 10 | 1,617 | 4.33% wrong | 0.19% wrong |
| **All 81 real photos** | **81** | **13,127** | **27.12% wrong (72.9%)** | **0.33% wrong (99.67%)** |
| All 114 photos (+33 synthetic sheets) | 114 | 19,859 | 33.76% wrong (6 failed) | 0.47% wrong (99.53%) |

### Sheetly benchmark (31 pages, CC BY 4.0)

Sheetly's 31 pages as flat renders and as simulated phone photos of the same pages. Every page was scanned through the hosted app's API
(`tools/sheetly_live.py`, 2026-12-22) and scored with Sheetly's ground truth and `score.py`: mean strict note F1 on page one. Sheetly and
Audiveris: their published outputs through the same scorer.

| Pages | Score Scanner | Sheetly | Audiveris 5.11 |
|---|---:|---:|---:|
| Simulated phone photos | 94.5% (median 98.3%) | 97.3% | 50.4% |
| Clean renders | 95.8% (median 97.8%) | 97.4% | 88.4% |

## 3. Lyrics (813 held-out real-print lines)

813 held-out lines from 44 real Mutopia pieces across clean prints, scans, and phone photos in English, German, Latin, and French. Thresholds were fitted on a separate 1,260-line dev split by piece. Read by the shipped reader, wide-gap segment readings included (rebuilt and re-read 2026-12-23). The line set and the benchmark scripts are not part of this repository.

| Split | Lines | Lines shown | Shown syllables right | Unmarked syllables right | Exact lines shown |
|---|---:|---:|---:|---:|---:|
| Clean print | 271 | 90.8% | 98.63% | 99.57% | 92.7% |
| Scan | 271 | 91.5% | 98.15% | 99.42% | 91.1% |
| Phone photo | 271 | 76.4% | 98.15% | 99.27% | 88.9% |
| **All test lines** | **813** | **86.2%** | **98.32%** | **99.43%** | **91.0%** |

Lines below `p_line < 0.71` are hidden. Individual low-confidence syllables (1.9% of shown syllables) are tinted.

## 4. Known limits

- Inline ambitus range notes printed inside the main staff and mixed lute-tablature pages can produce extra notes on page 1. Detached left-margin mensural incipit stubs are masked before OMR.
- Closed-score two-voice-per-staff hymnals use `copista` alone (89.6% pooled, median 2 wrong notes per voice per page). Bars whose durations do not match the time signature are tinted for inline editing.
- Handwritten scores are unsupported.
- Playback synthesizes notes and rhythms from SF3 soundfonts (`choir-piano.sf3` for choir/piano/woodblock clicks, plus lazy-loaded `instruments.sf3` for strings/winds/brass) via WebAudio (`spessasynth`). Sung vocal synthesis is not included.

## Reproducing

[`RUN.md`](RUN.md) section 7 reproduces the Sheetly benchmark and names the scorers of the CPDL and phone-photo benchmarks. The CPDL pages and the lyric line set are not redistributed.
