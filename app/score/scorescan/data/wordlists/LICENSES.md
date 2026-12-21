# Dictionaries of the lyric gate

`<lang>.txt.gz`: lower-case words, one per line (letters, `'` and `-` only; words of 3+ letters plus the listed short words), built by
`python -m lyricreader.wordlists build` from the sources below. Word lists are data kept apart from the code; each keeps its source's licence.

| file | sources | licence of the source |
|---|---|---|
| `eng.txt.gz` | SCOWL via Debian `wbritish-huge` + `wamerican-huge` (2020.12.07); Hunspell `en_GB` (LibreOffice) expanded with `unmunch`; archaic forms generated here (thee/thou, `-eth`/`-est`, `heav'n`, `o'er`, church and place names) | SCOWL: permissive (MIT-like, see the SCOWL README); en_GB: MPL-2.0 / LGPL-3 |
| `deu.txt.gz` | Debian `wngerman` (igerman98 / Björn Jacke) + Hunspell `de_DE` expanded | GPL-2+ |
| `fra.txt.gz` | Debian `wfrench` + Hunspell `fr` (Dicollecte) expanded | wfrench: GPL-2+; Dicollecte: MPL-2.0 |
| `ita.txt.gz` | Debian `witalian` (Davide G. M. Salvetti) | GPL-3+ |
| `spa.txt.gz` | Debian `wspanish` + Hunspell `es_ES` expanded | wspanish: public domain; es_ES: MPL-2.0 / LGPL-3 |
| `lat.txt.gz` | Wiktionary Latin entries and inflected forms (kaikki.org extract of 2026-11, https://kaikki.org/dictionary/Latin/), macrons removed, `j`/`i` and `u`/`v` spellings added; church and Vulgate forms added by hand | CC BY-SA 4.0 and GFDL (Wiktionary); attribution: Wiktionary contributors, https://en.wiktionary.org |

Redistribution: each list is its sources' words, lower-cased and filtered as described above, and keeps their licence. The GPL-2+ and GPL-3+ lists
are distributed under those licences (texts: `../../../LICENSES/GPL-2.0.txt`, `../../../LICENSES/GPL-3.0.txt`); `lat.txt.gz` is CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/legalcode); the MPL-2.0 sources are under https://mozilla.org/MPL/2.0/. None of these files is used
to train a model; they only answer "is this a word of the language".
