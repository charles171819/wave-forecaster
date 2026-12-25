"""The installable app breaks quietly if a file it lists is missing, so check they all exist."""
import json
import re
import struct
from pathlib import Path

from waveforecaster.spots import SPOTS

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


def test_every_spot_is_on_the_map():
    page = (SITE / "index.html").read_text()
    places = page.split("const PLACES = {")[1].split("\n};")[0]
    regions = page.split("const REGIONS = {")[1].split("\n};")[0]
    for key in SPOTS:
        assert re.search(rf"\b{key}: {{ at:", places), key
        assert f'"{key}"' in regions, key


def test_offline_map_tiles_exist():
    loops = re.findall(r"let x = (\d+); x <= (\d+); .*?let y = (\d+); y <= (\d+);.*?tiles/(\d+)/", (SITE / "sw.js").read_text())
    assert len(loops) == 2
    for x0, x1, y0, y1, z in (map(int, t) for t in loops):
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                assert (SITE / f"tiles/{z}/{x}/{y}.webp").exists()
