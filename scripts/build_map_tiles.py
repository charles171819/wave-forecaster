"""Build the satellite map tiles in site/tiles/ (only needed if the map area changes).

Source: ESA WorldCover Sentinel-2 median composite 2021, 10 m, cloud-free, CC BY 4.0
(public bucket, no key). We host the tiles ourselves so the map works with no signal.

    pip install rasterio scipy pillow
    python scripts/build_map_tiles.py site/tiles
"""
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy import ndimage

SRC = "https://esa-worldcover-s2.s3.amazonaws.com/rgbnir/2021/{0}/ESA_WorldCover_10m_2021_v200_{0}{1}_S2RGBNIR.tif"
R = 20037508.342789244
OCEAN = np.array([24, 54, 78], dtype=np.float32)   # open water, where the composite has no data

# (west, south, east, north), highest zoom to cut, zooms
AREAS = [
    ((-128.0, 45.8, -119.0, 49.8), 9, range(6, 10)),       # Washington + southern Vancouver Island
    ((-125.4, 46.5, -122.6, 48.9), 11, range(10, 12)),     # the coast and strait, in detail
    ((-118.6, 32.3, -116.4, 33.8), 11, range(8, 12)),      # San Diego
]


def tile_xy(lon, lat, z):
    n = 2 ** z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def mosaic(box, z):
    """RGB image on the web-map grid at zoom z, whole tiles only. Returns it with its first tile x, y."""
    w, s, e, n = box
    x0, y0 = (int(v) for v in tile_xy(w, n, z))
    x1, y1 = (int(v) + 1 for v in tile_xy(e, s, z))
    res = 2 * R / 2 ** z / 256
    shape = (4, (y1 - y0) * 256, (x1 - x0) * 256)
    out = np.zeros(shape, np.uint16)
    dst_t = from_origin(-R + x0 * 256 * res, R - y0 * 256 * res, res, res)
    for lat in range(math.floor(s) - 1, math.floor(n) + 1):
        for lon in range(math.floor(w) - 1, math.floor(e) + 2):
            url = SRC.format(f"N{lat:02d}", f"W{-lon:03d}")
            try:
                src = rasterio.open(url)
            except rasterio.errors.RasterioIOError:
                continue   # all ocean, no file
            with src:
                f = max(1, 2 ** int(math.log2(max(1, res * math.cos(math.radians(lat)) / 9.3))))
                side = 12000 // f
                a = src.read(out_shape=(4, side, side), resampling=Resampling.average)
                part = np.zeros(shape, np.uint16)
                reproject(a, part, src_transform=src.transform * src.transform.scale(f, f), src_crs=src.crs,
                          dst_transform=dst_t, dst_crs="EPSG:3857", src_nodata=0, dst_nodata=0,
                          resampling=Resampling.bilinear)
                out = np.where(out == 0, part, out)
            print("  read", lat, lon, flush=True)
    return tone(out, res), x0, y0


def tone(a, res):
    rgb, nir = a[:3].astype(np.float32), a[3]
    empty = (a[:3] == 0).all(axis=0)
    img = 255 * np.clip(rgb / 2400, 0, 1) ** (1 / 1.55)
    # Fade real water into the plain ocean color near the gaps, so the gaps don't show as boxes.
    near = np.exp(-ndimage.distance_transform_edt(~empty) * res / 9000) if empty.any() else np.zeros(empty.shape)
    water = (nir < 500) & (a[1] >= nir)
    mix = np.where(empty, 1, np.where(water, 0.35 + 0.65 * near, 0)).astype(np.float32)
    mix = np.where(water | empty, ndimage.gaussian_filter(mix, 1.0), mix)
    return (img * (1 - mix) + OCEAN[:, None, None] * mix).clip(0, 255).astype(np.uint8)


def main(out):
    for box, top, zooms in AREAS:
        print(box, top, flush=True)
        img, x0, y0 = mosaic(box, top)
        full = Image.fromarray(img.transpose(1, 2, 0))
        for z in sorted(zooms, reverse=True):
            f = 2 ** (top - z)
            # Tiles that only partly overlap the area at lower zooms are padded with ocean.
            ox, oy = x0 % f, y0 % f
            nx, ny = -(-(ox + full.width // 256) // f), -(-(oy + full.height // 256) // f)
            pad = Image.new("RGB", (nx * f * 256, ny * f * 256), tuple(int(v) for v in OCEAN))
            pad.paste(full, (ox * 256, oy * 256))
            small = pad.resize((nx * 256, ny * 256), Image.LANCZOS) if f > 1 else pad
            for i in range(nx):
                for j in range(ny):
                    p = out / str(z) / str(x0 // f + i) / f"{y0 // f + j}.webp"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    small.crop((i * 256, j * 256, (i + 1) * 256, (j + 1) * 256)).save(p, quality=72, method=6)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
