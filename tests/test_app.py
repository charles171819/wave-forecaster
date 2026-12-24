"""The installable app breaks quietly if a file it lists is missing, so check they all exist."""
import json
import re
import struct
from pathlib import Path

SITE = Path(__file__).parent.parent / "site"


def test_manifest_icons_exist_at_stated_size():
    manifest = json.loads((SITE / "manifest.webmanifest").read_text())
    for icon in manifest["icons"]:
        data = (SITE / icon["src"]).read_bytes()
        width, height = struct.unpack(">II", data[16:24])
        assert f"{width}x{height}" == icon["sizes"]


def test_offline_files_exist():
    shell = re.search(r"const SHELL = \[(.*?)\]", (SITE / "sw.js").read_text(), re.S).group(1)
    for name in re.findall(r'"([^"]+)"', shell):
        assert (SITE / name).exists(), name
