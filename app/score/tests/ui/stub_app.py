"""The app with a stand-in OMR engine (``stub_engine``), for the flows and tests that need no engine:
the upload, the page layout, the voice split, the lyric reader, the checks, the bar-to-page mapping, the messages and the player are all real.

    python tests/ui/stub_app.py            (PORT, GRADIO_SERVER_NAME as for app.py; STUB_DAMAGE="3:0" damages bar 3 of voice 0)
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import stub_engine  # noqa: E402

damage = {int(a): int(b) for a, b in (x.split(":") for x in os.environ.get("STUB_DAMAGE", "3:0").split(",") if x)}
stub_engine.install(damage, os.environ.get("STUB_STEM"))

import app  # noqa: E402

if __name__ == "__main__":
    app.build().launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=int(os.environ.get("PORT", "7860")),
                       **app.launch_kwargs())
