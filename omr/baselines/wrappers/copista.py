"""copista (copisteria reader): image -> MusicXML. $COPISTERIA_DIR is a checkout with models/ filled in."""
import os
import shutil
import sys
from pathlib import Path

from _common import fail, need_env, parse_args, run, workdir

a = parse_args(__doc__)
repo = Path(need_env("COPISTERIA_DIR"))
det = os.environ.get("COPISTA_DETECTOR", "28m")
if not (repo / "models" / "evidence-2m.pt").exists():
    fail(f"weights missing in {repo}/models (hf download kobimusic/copista-{det} --include '*.pt' --local-dir models)")
d = workdir()
img = d / ("page" + a.image.suffix)
shutil.copy(a.image, img)
run([sys.executable, "-m", "copisteria.pipeline", str(img), "--out", str(d / "out"), "--detector", det], cwd=repo)
outs = list((d / "out").glob("*.musicxml"))
if not outs:
    fail("copisteria wrote no MusicXML")
a.out.write_bytes(outs[0].read_bytes())
