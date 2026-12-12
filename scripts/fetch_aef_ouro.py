"""AlphaEarth (64-d, ano da unidade) para as 600 unidades OURO, que tiveram só S2 baixado (--no-aef) para o pacote cego.

Fonte gratuita: Source Cooperative (mesma rotina de scripts/build_unit_chips.py, sem Earth Engine pago).
Saída: data/chips/benchmark/<U####>/aef_<ano>.tif e data/interim/aef_ouro_log/<U####>.json (retomável).
"""
import json, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.acquisition.alphaearth import get_index  # noqa: E402
from bccgfm.acquisition.alphaearth_sourcecoop import https_vrt  # noqa: E402
from bccgfm.data.chips import write_tif  # noqa: E402
from bccgfm.paths import CHIPS, DATA, INTERIM  # noqa: E402

LOG = INTERIM / "aef_ouro_log"; LOG.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock(); _idx = {}


def aef_index():
    with _lock:
        if "i" not in _idx:
            _idx["i"] = pd.read_parquet(get_index(), columns=["crs", "path", "year", "utm_west", "utm_south", "utm_east", "utm_north"])
        return _idx["i"]


def read_aef(year, epsg, b):
    x0, y0, x1, y1 = b; idx = aef_index()
    t = idx[(idx.year == year) & (idx.crs == f"EPSG:{epsg}") & (idx.utm_west < x1) & (idx.utm_east > x0) & (idx.utm_south < y1) & (idx.utm_north > y0)]
    out = np.full((64, 256, 256), -128, dtype="int8"); dst_t = from_bounds(x0, y0, x1, y1, 256, 256)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="5"):
        for p in t.path:
            with rasterio.open("/vsicurl/" + https_vrt(p)) as src:
                with WarpedVRT(src, crs=f"EPSG:{epsg}", transform=dst_t, width=256, height=256, resampling=Resampling.nearest, nodata=-128) as vrt:
                    arr = vrt.read()
            m = arr[0] != -128; out[:, m] = arr[:, m]
    return out, len(t)


def job(uid):
    lf = LOG / f"{uid}.json"
    if lf.exists() and json.loads(lf.read_text()).get("status") == "ok":
        return "skip", uid
    meta = json.loads((INTERIM / "chips_log" / f"{uid}.json").read_text()); y = int(meta["year"]); t0 = time.time()
    out = CHIPS / "benchmark" / uid / f"aef_{y}.tif"
    try:
        if not out.exists():
            a, nt = read_aef(y, meta["epsg"], meta["bounds_utm"])
            write_tif(out, a, meta["bounds_utm"], meta["epsg"], nodata=-128, descriptions=[f"A{i:02d}" for i in range(64)])
        with rasterio.open(out) as s:
            v = float((s.read(1) != -128).mean())
        rec = {"unit_id": uid, "status": "ok", "valid_frac": v, "segundos": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        rec = {"unit_id": uid, "status": "falha", "erro": str(e)[:300], "tb": traceback.format_exc()[-500:]}
    lf.write_text(json.dumps(rec)); return rec["status"], uid


if __name__ == "__main__":
    ids = pd.read_csv(DATA / "reference" / "benchmark" / "sample_master.csv").unit_id.tolist()
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with ThreadPoolExecutor(w) as ex:
        for i, f in enumerate(as_completed([ex.submit(job, u) for u in ids]), 1):
            st, u = f.result()
            if st != "skip": print(f"[{i}/{len(ids)}] {st} {u}", flush=True)
    print("FIM_AEF_OURO", flush=True)
