"""Build the dictionaries of the lyric gate (``scorescan/data/wordlists/<lang>.txt.gz``) from redistributable sources.

    python -m lyricreader.wordlists build --out scorescan/data/wordlists [--latin kaikki-latin.jsonl]

Sources (licences in ``scorescan/data/wordlists/LICENSES.md``), all read from files on disk, none fetched here:
  eng  Debian ``british-english-huge`` + ``american-english-huge`` (SCOWL) + Hunspell en_GB expansion + archaic forms (thee/thou, -eth/-est, o'er ...)
  deu  Debian ``ngerman`` (GPL-2+) + Hunspell de_DE expansion
  fra  Debian ``french`` + Hunspell fr expansion (MPL-2.0)
  ita  Debian ``italian`` (GPL-3+)
  spa  Debian ``spanish`` + Hunspell es_ES expansion (MPL-2.0)
  lat  Wiktionary Latin entries and inflected forms (kaikki.org extract, CC BY-SA 4.0, macrons removed) + church / Vulgate forms
Words are lower case, letters (and ' -) only, one per line, gzip.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

OK = re.compile(r"^[^\W\d_]+(?:['\-][^\W\d_]+)*$", re.UNICODE)

ARCHAIC_ENG = """thee thou thy thine thyself ye hath hast doth dost didst art wert wast wilt shalt canst couldst wouldst shouldst mayst
 saith sayeth sayest o'er e'er ne'er e'en ev'n heav'n heav'nly ev'ry ev'rything op'ning list'ning pow'r pow'rs flow'rs tow'r show'r
 whence hence thence whither hither thither wherefore therefore thereof thereto herein wherein ere lo behold verily amen alleluia hallelujah hosanna
 hosannah selah emmanuel immanuel jehovah zion sion jesu jesus christ lord's god's thro' tho' 'neath 'twas 'tis 'twere vouchsafe vouchsafed
 hearken hearkened beseech beseeched betwixt amidst amongst whilst unto wherewith whereof whereby whosoever whatsoever whensoever wheresoe'er
 ofttimes oft sith methinks methought lowly bethlehem nazareth galilee jordan jerusalem israel judah gethsemane calvary golgotha capernaum
 sabaoth cherubim seraphim thrones dominions alleluias hosannas gloria excelsis deo nunc dimittis magnificat benedictus agnus dei kyrie eleison
 christe sanctus miserere nobis pacem dona nobis""".split()


def norm(w: str) -> str:
    w = unicodedata.normalize("NFC", w.strip().lower()).replace("’", "'")
    return w


def keep(w: str, lang: str) -> bool:
    return bool(OK.match(w)) and len(w) <= 40 and (len(w) >= 3 or w in SHORT.get(lang, ()))


SHORT = {  # one- and two-letter words that exist (the 3+ letter rule drops everything else: stray fragments are not words)
    "eng": set("a i o an as at be by do go he if in is it me my no of oh on or so to up us we ye am".split()),
    "deu": set("o ah an am da du er es ia im in ja so um zu ob wo ihr ich".split()),
    "fra": set("à a au ce de du en et il je la le ma me mi ne ô on ou où se si sa ta te tu un y ai eu ni".split()),
    "lat": set("a o e ad et in ab ex de me te se ut sed est es ei qui cum non sum ac ah".split()),
    "ita": set("a e i o è ad ai al da di do en il in io la le lo ma me mi ne ni no o ci su se si te ti tu un va vi".split()),
    "spa": set("a e o u y al el en es la le lo me mi no se si su te tu un ya yo mu ay ve va da di ir".split()),
}


def archaic_eng(base: set) -> set:
    """thou/ye verb forms and poetic contractions of words that are in the base list: sing -> singeth singest, love -> loveth lovest."""
    out = set(ARCHAIC_ENG)
    for w in base:
        if not (3 <= len(w) <= 9) or "'" in w or "-" in w:
            continue
        if w.endswith("e"):
            out.update((w + "th", w + "st", w[:-1] + "eth", w[:-1] + "est", w + "d'"))
        else:
            out.update((w + "eth", w + "est"))
        if w.endswith(("er", "ow", "ower", "ay")):
            out.add(w[:-1] + "'" + w[-1])  # pow'r style
    for w in ("heaven", "even", "ever", "over", "never", "evening", "every", "seven", "given", "risen", "driven", "open", "power", "flower", "tower", "shower",
              "heavenly", "listening", "wandering", "trembling", "morning", "dying", "living", "loving", "praying"):
        for i in range(1, len(w) - 1):
            out.add(w[:i] + "'" + w[i + 1:])  # heav'n, ev'ry, op'ning
    return {w for w in out if w}


def read_words(path: Path, enc="utf8") -> set:
    return {norm(l) for l in Path(path).read_text(encoding=enc, errors="replace").split("\n") if l.strip()}


def unmunch(dic: Path, aff: Path) -> set:
    r = subprocess.run(["unmunch", str(dic), str(aff)], capture_output=True, text=True, errors="replace", timeout=600)
    if r.returncode:
        raise RuntimeError(f"unmunch {dic} failed: {r.stderr[-300:]}")
    return {norm(l) for l in r.stdout.split("\n") if l.strip()}


def strip_marks(w: str) -> str:
    """Latin macrons / breves off: sung text does not show them."""
    d = unicodedata.normalize("NFD", w)
    return unicodedata.normalize("NFC", "".join(c for c in d if unicodedata.category(c) != "Mn" or c in "̈"))  # keep diaeresis (Latin ë, ï)


def latin_words(jsonl: Path) -> set:
    out = set()
    with open(jsonl, encoding="utf8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("lang_code") != "la":
                continue
            out.add(norm(strip_marks(d["word"])))
            for fm in d.get("forms", ()):
                t = fm.get("form", "")
                if t and " " not in t and not t.startswith(("no-table", "la-", "-")) and "table-tags" not in fm.get("tags", ()):
                    out.add(norm(strip_marks(t)))
    out.update(w.replace("j", "i") for w in list(out) if "j" in w)
    out.update(w.replace("v", "u") for w in list(out) if "v" in w)  # u/v spelling of older prints
    out.update(CHURCH_LAT)
    return out


CHURCH_LAT = set("""kyrie eleison christe gloria excelsis deo pax hominibus bonae voluntatis laudamus benedicimus adoramus glorificamus gratias agimus
 propter magnam gloriam tuam domine rex caelestis pater omnipotens filius unigenite jesu iesu spiritus sanctus agnus dei qui tollis peccata mundi miserere nobis
 suscipe deprecationem nostram sedes ad dexteram patris quoniam solus sanctus dominus altissimus cum in gloria amen credo unum patrem factorem coeli caeli terrae
 visibilium omnium invisibilium sanctus sabaoth pleni sunt coeli caeli et terra hosanna benedictus qui venit nomine dona pacem requiem aeternam luceat eis
 dies irae tuba mirum ave maria gratia plena tecum benedicta tu mulieribus fructus ventris tui sancta mater ora pro nobis peccatoribus nunc hora mortis nostrae
 magnificat anima mea dominum exsultavit spiritus meus salutari alleluia alleluja laudate eum omnes gentes tantum ergo sacramentum veneremur cernui
 veni creator spiritus mentes tuorum visita salve regina misericordiae vita dulcedo spes nostra exsules filii evae gementes flentes lacrimarum valle
 stabat mater dolorosa juxta crucem lacrimosa dum pendebat o jesu christe adoro te devote latens deitas pange lingua gloriosi corporis mysterium
 te deum laudamus confitemur dominum fines terrae adveniat regnum fiat voluntas sicut coelo caelo panem quotidianum debita remitte dimittimus
 libera malo nunc dimittis servum secundum verbum pace oculi salutare quod parasti ante faciem populorum lumen revelationem gentium plebis israel
 gaudeamus igitur juvenes dum sumus post jucundam juventutem molestam senectutem nos habebit humus ubi sunt qui ante nos in mundo fuere
 adeste fideles laeti triumphantes venite bethlehem natum videte regem angelorum adoremus dominum viderunt omnes fines terrae salutare dei nostri""".split())
CHURCH_LAT |= {w.replace("j", "i") for w in CHURCH_LAT}


def build(out: Path, latin: Path | None, dict_dir=Path("/usr/share/dict"), hs=Path("/usr/share/hunspell")):
    out.mkdir(parents=True, exist_ok=True)
    lists = {}
    eng = read_words(dict_dir / "british-english-huge") | read_words(dict_dir / "american-english-huge") | unmunch(hs / "en_GB.dic", hs / "en_GB.aff")
    eng |= archaic_eng({w for w in eng if OK.match(w)})
    lists["eng"] = eng
    lists["deu"] = read_words(dict_dir / "ngerman") | unmunch(hs / "de_DE.dic", hs / "de_DE.aff")
    lists["fra"] = read_words(dict_dir / "french") | unmunch(hs / "fr_FR.dic", hs / "fr_FR.aff")
    lists["ita"] = read_words(dict_dir / "italian")
    lists["spa"] = read_words(dict_dir / "spanish") | unmunch(hs / "es_ES.dic", hs / "es_ES.aff")
    if latin:
        lists["lat"] = latin_words(latin)
    for lang, ws in lists.items():
        ws = {w for w in ws if keep(w, lang)} | SHORT[lang]
        with gzip.open(out / f"{lang}.txt.gz", "wt", encoding="utf8", compresslevel=9) as f:
            f.write("\n".join(sorted(ws)))
        print(lang, len(ws))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--latin", help="kaikki.org Latin JSON lines extract of Wiktionary")
    a = ap.parse_args(argv)
    build(Path(a.out), Path(a.latin) if a.latin else None)


if __name__ == "__main__":
    main()
