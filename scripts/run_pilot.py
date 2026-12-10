"""Piloto de dados (Fase 1): 1 sítio por estado, set-out/2024.

Para cada sítio: S2 L2A pré (jul-ago/2024) e pós (out/2024) via Planetary Computer, MCD64A1 (PC),
FIRMS (arquivo anual por país), MapBiomas Fogo (GCS público -> GEE), AlphaEarth 2024 (Source Coop),
chips 256x256 e manifesto CSV/Parquet. Nenhum produto é tratado como verdade: tudo é "produto avaliado".
"""
import json
import sys
import time
import traceback
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.acquisition import alphaearth_sourcecoop, firms, mapbiomas_fogo, mcd64a1, sentinel2  # noqa: E402
from bccgfm.data.chips import iter_chips, write_tif  # noqa: E402
from bccgfm.geo import Site  # noqa: E402
from bccgfm.paths import CHIPS, INTERIM, PILOT, RAW, SITES  # noqa: E402
from pyproj import Transformer  # noqa: E402

PRE = "2024-07-01/2024-08-20"
POST = "2024-10-01/2024-10-31"
MAXCLOUD = 20
SCL_INVALID = {0, 1, 3, 8, 9, 10, 11}  # sem dado, saturado, sombra de nuvem, nuvem média/alta, cirrus, neve
log = {"started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "sites": {}}


def s2_for(site, window):
    for prov in ("pc", "es"):
        try:
            items = sentinel2.search(site.bounds_wgs84(), window, MAXCLOUD, provider=prov)
            date, its = sentinel2.best_date_items(items)
            if not its:
                continue
            ds = sentinel2.load_cube(its, site.bounds_utm(), site.epsg, provider=prov)
            if prov == "es":
                ds = ds.rename({v: k for k, v in sentinel2.ES_NAMES.items() if v in ds})
            return date, its, ds, prov
        except Exception as e:  # noqa: BLE001
            print("  S2 falhou em", prov, e)
    raise RuntimeError("S2 indisponível nas duas fontes")


feats = json.loads((SITES / "pilot_sites.geojson").read_text())["features"]
viirs = RAW / "firms" / "viirs-snpp_2024_Brazil.csv"
modis = RAW / "firms" / "modis_2024_Brazil.csv"
rows = []
for f in feats:
    p = f["properties"]
    site = Site(p["site_id"], p["state"], p["biome"], p["lon"], p["lat"], p["size_m"])
    b_utm, epsg = site.bounds_utm(), site.epsg
    st = log["sites"][site.site_id] = {"state": site.state, "biome": site.biome, "epsg": epsg, "bounds_utm": b_utm}
    print(f"== {site.site_id} ({site.state}/{site.biome}) EPSG:{epsg}")
    sdir = INTERIM / "pilot" / site.site_id
    bands = sentinel2.S2_BANDS + ["SCL"]

    # --- Sentinel-2 pré e pós
    cubes = {}
    for tag, win in (("pre", PRE), ("post", POST)):
        date, its, ds, prov = s2_for(site, win)
        arr = np.stack([ds[b].values for b in bands]).astype("uint16")
        write_tif(sdir / f"s2_{tag}_{date}.tif", arr, b_utm, epsg, nodata=0, descriptions=bands)
        cubes[tag] = (date, arr, [i.id for i in its], prov, float(np.mean([i.properties["eo:cloud_cover"] for i in its])))
        st[f"s2_{tag}"] = {"date": date, "items": [i.id for i in its], "provider": prov, "shape": list(arr.shape)}
        print(f"  S2 {tag}: {date} {len(its)} item(s) via {prov}, shape {arr.shape}")
    pre_date, post_date = cubes["pre"][0], cubes["post"][0]

    # --- MCD64A1 (PC) entre pré e pós
    try:
        items = mcd64a1.search(site.bounds_wgs84(), f"{pre_date[:7]}-01/{post_date}")
        bd = mcd64a1.load_burn_date(items, b_utm, epsg)
        d0 = pd.Timestamp(pre_date).dayofyear; d1 = pd.Timestamp(post_date).dayofyear
        v = bd.values.astype("int16")
        burned = ((v >= d0) & (v <= d1)).any(axis=0).astype("uint8")
        doy = np.where((v >= d0) & (v <= d1), v, 0).max(axis=0).astype("int16")
        write_tif(sdir / "mcd64a1_burned_pre_post.tif", np.stack([burned, doy.astype("uint8") * 0 + burned]).astype("uint8")[:1],
                  b_utm, epsg, descriptions=["mcd64a1_burned"])
        write_tif(sdir / "mcd64a1_burndate_doy.tif", doy, b_utm, epsg, descriptions=["burn_doy_2024"])
        st["mcd64a1"] = {"status": "ok", "items": [i.id for i in items], "burned_px_10m": int(burned.sum())}
        print("  MCD64A1 ok:", [i.id for i in items], "px queimados(10m):", int(burned.sum()))
    except Exception as e:  # noqa: BLE001
        burned = doy = None
        st["mcd64a1"] = {"status": f"falhou: {e}"}; print("  MCD64A1 falhou", e)

    # --- FIRMS (arquivo anual por país, sem chave)
    pts = {}
    for name, csv in (("viirs_snpp", viirs), ("modis", modis)):
        d = firms.read_points(csv, site.bounds_wgs84(), pre_date, post_date)
        g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.longitude, d.latitude), crs=4326).to_crs(epsg)
        g.to_file(sdir / f"firms_{name}_pre_post.geojson", driver="GeoJSON") if len(g) else None
        pts[name] = g
    st["firms"] = {k: int(len(v)) for k, v in pts.items()}
    print("  FIRMS pontos pré->pós:", st["firms"])

    # --- MapBiomas Fogo (produto avaliado): GCS público, depois GEE
    mb_status = None
    try:
        arr, _ = mapbiomas_fogo.read_window_gcs("monthly", 2024, site.bounds_wgs84())
        mb_status = "ok_gcs"
    except Exception as e:  # noqa: BLE001
        mb_status = "bloqueado_gcs_403"
        st["mapbiomas_gcs_erro"] = str(e)[:300]
        # ee.Initialize() sem credencial trava esperando autenticação; checamos o arquivo antes.
        cred = Path.home() / ".config" / "earthengine" / "credentials"
        if cred.exists():
            mb_status = "gee_credencial_presente (export via mapbiomas_fogo.export_gee)"
        else:
            mb_status = "bloqueado: GCS 403 e GEE sem credencial"
            st["mapbiomas_gee_erro"] = "~/.config/earthengine/credentials inexistente (rodar earthengine authenticate)"
    st["mapbiomas_fogo"] = mb_status; print("  MapBiomas Fogo:", mb_status)

    # --- AlphaEarth 2024 (Source Cooperative)
    try:
        aef = alphaearth_sourcecoop.read_site(2024, epsg, b_utm)
        write_tif(sdir / "aef_2024.tif", aef, b_utm, epsg, nodata=-128, descriptions=[f"A{i:02d}" for i in range(64)])
        st["alphaearth"] = {"status": "ok", "valid_frac": float((aef[0] != -128).mean())}
        print("  AlphaEarth ok, frac válida", st["alphaearth"]["valid_frac"])
    except Exception as e:  # noqa: BLE001
        aef = None; st["alphaearth"] = {"status": f"falhou: {e}"}; print("  AlphaEarth falhou", e)

    # --- dNBR apenas como diagnóstico (NÃO é rótulo)
    def nbr(a):
        nir = (a[bands.index("B8A")].astype("float32") - 1000) / 1e4
        sw = (a[bands.index("B12")].astype("float32") - 1000) / 1e4
        return (nir - sw) / (nir + sw + 1e-6)
    dnbr = nbr(cubes["pre"][1]) - nbr(cubes["post"][1])
    write_tif(sdir / "dnbr_diagnostico.tif", dnbr.astype("float32"), b_utm, epsg, descriptions=["dNBR_pre_minus_post"])

    # --- chips 256x256
    to_wgs = Transformer.from_crs(epsg, 4326, always_xy=True)
    for r, c, (ys, xs), cb in iter_chips(b_utm, cubes["pre"][1].shape[1:]):
        cid = f"{site.site_id}_r{r}c{c}"
        cdir = CHIPS / "pilot" / cid
        files = {}
        for tag in ("pre", "post"):
            files[f"s2_{tag}"] = str(write_tif(cdir / f"s2_{tag}.tif", cubes[tag][1][:, ys, xs], cb, epsg, nodata=0, descriptions=bands).relative_to(CHIPS.parent.parent))
        if burned is not None:
            files["mcd64a1"] = str(write_tif(cdir / "mcd64a1_burned.tif", burned[ys, xs], cb, epsg).relative_to(CHIPS.parent.parent))
        if aef is not None:
            files["aef_2024"] = str(write_tif(cdir / "aef_2024.tif", aef[:, ys, xs], cb, epsg, nodata=-128).relative_to(CHIPS.parent.parent))
        scl_pre, scl_post = cubes["pre"][1][-1, ys, xs], cubes["post"][1][-1, ys, xs]
        valid = ~np.isin(scl_pre, list(SCL_INVALID)) & ~np.isin(scl_post, list(SCL_INVALID))
        nfire = {k: int(((v.geometry.x >= cb[0]) & (v.geometry.x < cb[2]) & (v.geometry.y >= cb[1]) & (v.geometry.y < cb[3])).sum()) if len(v) else 0 for k, v in pts.items()}
        wx0, wy0 = to_wgs.transform(cb[0], cb[1]); wx1, wy1 = to_wgs.transform(cb[2], cb[3])
        rows.append({
            "chip_id": cid, "site_id": site.site_id, "state": site.state, "biome": site.biome, "epsg": epsg,
            "minx": cb[0], "miny": cb[1], "maxx": cb[2], "maxy": cb[3],
            "lon_min": wx0, "lat_min": wy0, "lon_max": wx1, "lat_max": wy1,
            "date_pre": pre_date, "date_post": post_date,
            "s2_pre_items": ";".join(cubes["pre"][2]), "s2_post_items": ";".join(cubes["post"][2]),
            "s2_provider": cubes["post"][3], "cloud_cover_scene_pre": cubes["pre"][4], "cloud_cover_scene_post": cubes["post"][4],
            "valid_frac_scl": float(valid.mean()),
            "dnbr_gt_0p27_frac_diag": float((dnbr[ys, xs] > 0.27).mean()),
            "mcd64a1_burned_frac": float(burned[ys, xs].mean()) if burned is not None else np.nan,
            "viirs_snpp_points": nfire["viirs_snpp"], "modis_points": nfire["modis"],
            "has_fire_point": int(nfire["viirs_snpp"] + nfire["modis"] > 0),
            "mapbiomas_fogo_status": mb_status, "alphaearth_status": st["alphaearth"]["status"][:20],
            "sources": "S2L2A:" + cubes["post"][3] + "|MCD64A1:planetarycomputer|FIRMS:country_csv|AEF:sourcecoop|MapBiomas:" + mb_status,
            "label_status": "SEM_REFERENCIA (interpretacao S2 cega pendente)",
            "files": json.dumps(files),
        })

man = pd.DataFrame(rows)
man.to_csv(PILOT / "manifest_pilot.csv", index=False)
man.to_parquet(PILOT / "manifest_pilot.parquet", index=False)
log["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
(PILOT / "pilot_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str))
print(man.groupby("state").agg(chips=("chip_id", "count"), valid=("valid_frac_scl", "mean"), viirs=("viirs_snpp_points", "sum"),
                               mcd=("mcd64a1_burned_frac", "mean"), dnbr=("dnbr_gt_0p27_frac_diag", "mean")))
