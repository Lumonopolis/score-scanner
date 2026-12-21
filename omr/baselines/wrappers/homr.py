"""homr CLI: image -> MusicXML. Weights are downloaded by homr on first use."""
import shutil
import sys
from pathlib import Path

from _common import fail, parse_args, run, workdir

a = parse_args(__doc__)
exe = Path(sys.executable).parent / "homr"
if not exe.exists():
    fail(f"homr executable not found next to {sys.executable}")
d = workdir()
img = d / ("page" + a.image.suffix)
shutil.copy(a.image, img)
run([str(exe), str(img)])
x = d / "page.musicxml"
if not x.exists():
    fail("homr finished without writing page.musicxml; files: " + str(sorted(p.name for p in d.iterdir())))
a.out.write_bytes(x.read_bytes())
