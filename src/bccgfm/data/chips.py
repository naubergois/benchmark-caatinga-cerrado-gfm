"""Corte de cubos de sítio em chips 256x256 e escrita de GeoTIFFs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds

CHIP = 256


def write_tif(path: Path, arr: np.ndarray, bounds, epsg: int, nodata=None, descriptions=None, compress="deflate"):
    arr = arr if arr.ndim == 3 else arr[None]
    c, h, w = arr.shape
    prof = dict(driver="GTiff", height=h, width=w, count=c, dtype=arr.dtype, crs=f"EPSG:{epsg}",
                transform=from_bounds(*bounds, w, h), compress=compress, tiled=True, blockxsize=256, blockysize=256)
    if nodata is not None:
        prof["nodata"] = nodata
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr)
        if descriptions:
            for i, d in enumerate(descriptions, 1):
                dst.set_band_description(i, d)
    return path


def iter_chips(bounds_utm, shape_hw, res: int = 10, size: int = CHIP):
    """Gera (row, col, window_slices, chip_bounds) sem sobreposição; descarta bordas incompletas."""
    x0, y0, x1, y1 = bounds_utm
    h, w = shape_hw
    for r in range(h // size):
        for c in range(w // size):
            ys, xs = slice(r * size, (r + 1) * size), slice(c * size, (c + 1) * size)
            cb = (x0 + c * size * res, y1 - (r + 1) * size * res, x0 + (c + 1) * size * res, y1 - r * size * res)
            yield r, c, (ys, xs), cb
