"""Chips 256x256 (10 m) centrados em unidades da amostra (ouro e subconjunto do pool prata).

- Grade: UTM WGS84 da zona da unidade, bordas em múltiplos de 10 m (grade S2). O pixel (128, 128) contém o
  centro da unidade; o plot de 30 m = pixels [127:130, 127:130].
- S2 L2A (Planetary Computer; fallback Earth Search): para cada janela (pré 1/jun-15/jul, pós 15/out-30/nov;
  se não houver cena válida, janelas estendidas 1/mai-31/jul e 1/out-15/dez), escolhe a DATA com o plot
  livre de nuvem (SCL) e a maior fração válida no chip, entre até 5 datas candidatas ordenadas por nuvem.
- Offset de reflectância: +1000 só quando s2:processing_baseline >= 04.00 (registrado como boa_offset).
- AlphaEarth anual (Source Cooperative, int8 quantizado; -128 = sem dado).
"""
from __future__ import annotations

import math

import numpy as np
from pyproj import Transformer

from ..acquisition import sentinel2
from ..geo import utm_epsg

CHIP = 256
RES = 10
SCL_VALID = {4, 5, 6, 7, 11}  # vegetação, solo, água, não classificado, neve (sem nuvem/sombra)
WINDOWS = {
    "pre": [("06-01", "07-15"), ("05-01", "07-31")],
    "post": [("10-15", "11-30"), ("10-01", "12-15")],
}
BANDS = sentinel2.S2_BANDS + ["SCL"]


def chip_geometry(lon: float, lat: float):
    epsg = utm_epsg(lon, lat)
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    px, py = math.floor(x / RES), math.floor(y / RES)  # pixel que contém o centro
    x0 = (px - 128) * RES; y1 = (py + 1 + 128) * RES  # linha 128 contém y
    return epsg, (x0, y1 - CHIP * RES, x0 + CHIP * RES, y1)


def bounds_wgs84(epsg, b):
    t = Transformer.from_crs(epsg, 4326, always_xy=True)
    xs, ys = zip(*[t.transform(x, y) for x, y in [(b[0], b[1]), (b[0], b[3]), (b[2], b[1]), (b[2], b[3])]])
    return (min(xs), min(ys), max(xs), max(ys))


def _offset(items):
    try:
        return 1000 if max(float(i.properties.get("s2:processing_baseline", "0")) for i in items) >= 4.0 else 0
    except ValueError:
        return 0


def _load(items, b_utm, epsg, provider):
    ds = sentinel2.load_cube(items, b_utm, epsg, bands=BANDS, provider=provider)
    if provider != "pc":
        ds = ds.rename({v: k for k, v in sentinel2.ES_NAMES.items() if v in ds})
    return np.stack([ds[bn].values for bn in BANDS]).astype("uint16")


def pick_scene(year: int, tag: str, epsg: int, b_utm, provider="pc", max_cand: int = 4):
    """Devolve dict com date, items, arr (11, 256, 256) uint16, boa_offset, valid_chip, valid_plot, window.

    Carrega as 11 bandas da data candidata (ordem: menor nuvem da cena) e aceita a primeira com o plot 100%
    válido e >= 90% do chip válido; senão fica com a melhor (plot válido, depois chip válido).
    """
    bw = bounds_wgs84(epsg, b_utm)
    best = None
    for w0, w1 in WINDOWS[tag]:
        items = sentinel2.search(bw, f"{year}-{w0}/{year}-{w1}", max_cloud=60, provider=provider)
        by_date: dict[str, list] = {}
        for it in items:
            by_date.setdefault(it.datetime.date().isoformat(), []).append(it)
        dates = sorted(by_date, key=lambda d: np.mean([i.properties.get("eo:cloud_cover", 100) for i in by_date[d]]))
        for d in dates[:max_cand]:
            arr = _load(by_date[d], b_utm, epsg, provider)
            ok = np.isin(arr[BANDS.index("SCL")], list(SCL_VALID))
            vchip, vplot = float(ok.mean()), float(ok[127:130, 127:130].mean())
            if best is None or (vplot, vchip) > best["key"]:
                best = {"key": (vplot, vchip), "date": d, "items": by_date[d], "arr": arr, "window": (w0, w1)}
            if vplot == 1.0 and vchip >= 0.9:
                break
        if best and best["key"][0] == 1.0 and best["key"][1] >= 0.8:
            break
    if best is None:
        raise RuntimeError(f"sem cena S2 {tag} {year}")
    vplot, vchip = best["key"]
    return {"date": best["date"], "items": [i.id for i in best["items"]], "arr": best["arr"],
            "boa_offset": _offset(best["items"]), "valid_chip": vchip, "valid_plot": vplot,
            "window": f"{best['window'][0]}..{best['window'][1]}", "provider": provider}


def reflectance(arr: np.ndarray, offset: int, band: str) -> np.ndarray:
    a = arr[BANDS.index(band)].astype("float32")
    r = (a - offset) / 10000.0
    r[arr[BANDS.index(band)] == 0] = np.nan
    return r


def nbr_of(arr, offset):
    nir, sw = reflectance(arr, offset, "B8A"), reflectance(arr, offset, "B12")
    return (nir - sw) / (nir + sw + 1e-6)
