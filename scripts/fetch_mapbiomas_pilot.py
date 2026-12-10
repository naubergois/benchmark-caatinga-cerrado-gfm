"""MapBiomas Fogo (Col. 5.1, mensal 2024) para os 3 sítios piloto via Google Earth Engine.

PRODUTO AVALIADO, NUNCA VERDADE. Usa o projeto Cloud `benchmark-caatinga-cerrado` (EE não comercial, sem billing).
Para cada sítio:
  data/raw/mapbiomas_fogo/<site>_monthly2024_30m.tif   -> recorte bruto (valor = mês da queimada 1..12, 0 = não)
  data/raw/mapbiomas_fogo/<site>_annual2024_30m.tif    -> recorte bruto anual 2024 (1 = queimado)
  data/interim/pilot/<site>/mapbiomas_month_2024.tif   -> mês reprojetado (vizinho) para a grade S2 10 m
  data/interim/pilot/<site>/mapbiomas_monthly.tif      -> binário: queimado em mês ∈ [mês(pré), mês(pós)] (lido por reference/frame.py)
  data/chips/pilot/<chip>/mapbiomas_burned.tif         -> recorte 256x256 do binário
Atualiza manifest_pilot.csv/.parquet, pilot_log.json e grava data/pilot/mapbiomas_pilot_summary.json.
Janela: a resolução do produto é MENSAL, então a janela cobre os meses inteiros de pré e pós (pode incluir
queimadas um pouco antes da data pré ou depois da pós; o MCD64A1 usa o dia exato). Registrado no resumo.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.acquisition import mapbiomas_fogo  # noqa: E402
from bccgfm.data.chips import iter_chips, write_tif  # noqa: E402
from bccgfm.paths import CHIPS, INTERIM, PILOT, RAW, ROOT, SITES  # noqa: E402

YEAR = 2024
project = mapbiomas_fogo.init_ee()
feats = json.loads((SITES / "pilot_sites.geojson").read_text())["features"]
man = pd.read_csv(PILOT / "manifest_pilot.csv")
raw_dir = RAW / "mapbiomas_fogo"; raw_dir.mkdir(parents=True, exist_ok=True)
summary = {"run": time.strftime("%Y-%m-%d %H:%M:%S %z"), "ee_project": project,
           "asset_monthly": mapbiomas_fogo.GEE_ASSETS["monthly"], "asset_annual": mapbiomas_fogo.GEE_ASSETS["annual"],
           "nota": "produto avaliado, nunca verdade; janela mensal [mês pré, mês pós]", "sites": {}}
man["mapbiomas_burned_frac"] = np.nan

for f in feats:
    p = f["properties"]; sid = p["site_id"]; epsg = p["epsg"]
    c = np.array(f["geometry"]["coordinates"][0])
    bbox = [c[:, 0].min() - 0.002, c[:, 1].min() - 0.002, c[:, 0].max() + 0.002, c[:, 1].max() + 0.002]
    rows = man.site_id == sid
    pre, post = man.loc[rows, "date_pre"].iloc[0], man.loc[rows, "date_post"].iloc[0]
    m0, m1 = int(pre[5:7]), int(post[5:7])
    raw_m = raw_dir / f"{sid}_monthly{YEAR}_30m.tif"; raw_a = raw_dir / f"{sid}_annual{YEAR}_30m.tif"
    t0 = time.time()
    mapbiomas_fogo.export_gee("monthly", YEAR, bbox, str(raw_m), scale=30, crs=f"EPSG:{epsg}", raw=True)
    mapbiomas_fogo.export_gee("annual", YEAR, bbox, str(raw_a), scale=30, crs=f"EPSG:{epsg}")
    sdir = INTERIM / "pilot" / sid
    with rasterio.open(sdir / "dnbr_diagnostico.tif") as g:
        H, W, T = g.height, g.width, g.transform
    month = np.zeros((H, W), "uint8")
    with rasterio.open(raw_m) as s:
        reproject(s.read(1), month, src_transform=s.transform, src_crs=s.crs, dst_transform=T, dst_crs=f"EPSG:{epsg}",
                  resampling=Resampling.nearest)
    ann = np.zeros((H, W), "uint8")
    with rasterio.open(raw_a) as s:
        reproject(s.read(1), ann, src_transform=s.transform, src_crs=s.crs, dst_transform=T, dst_crs=f"EPSG:{epsg}",
                  resampling=Resampling.nearest)
    burned = ((month >= m0) & (month <= m1)).astype("uint8")
    bounds = rasterio.transform.array_bounds(H, W, T); b_utm = (bounds[0], bounds[1], bounds[2], bounds[3])
    write_tif(sdir / "mapbiomas_month_2024.tif", month, b_utm, epsg, descriptions=["burned_month_2024"])
    write_tif(sdir / "mapbiomas_monthly.tif", burned, b_utm, epsg, descriptions=[f"mapbiomas_burned_m{m0}_m{m1}"])
    mcd_p = sdir / "mcd64a1_burned_pre_post.tif"
    with rasterio.open(mcd_p) as s:
        mcd = s.read(1)
    both = int(((burned == 1) & (mcd == 1)).sum()); union = int(((burned == 1) | (mcd == 1)).sum())
    hist = {int(k): int(v) for k, v in zip(*np.unique(month[month > 0], return_counts=True))}
    summary["sites"][sid] = {
        "state": p["state"], "biome": p["biome"], "date_pre": pre, "date_post": post, "meses_janela": [m0, m1],
        "raw_monthly": str(raw_m.relative_to(ROOT)), "raw_monthly_bytes": raw_m.stat().st_size,
        "raw_annual": str(raw_a.relative_to(ROOT)), "raw_annual_bytes": raw_a.stat().st_size,
        "grade_s2_10m": [H, W], "px10m_total": H * W,
        "px10m_queimado_janela": int(burned.sum()), "frac_queimado_janela": float(burned.mean()),
        "px10m_queimado_ano2024": int((ann > 0).sum()), "hist_mes_px10m": hist,
        "mcd64a1_px10m": int(mcd.sum()), "iou_mapbiomas_mcd64a1": both / union if union else None,
        "segundos": round(time.time() - t0, 1)}
    print(sid, summary["sites"][sid])
    # chips
    for r, cc, (ys, xs), cb in iter_chips(b_utm, (H, W)):
        cid = f"{sid}_r{r}c{cc}"
        fp = write_tif(CHIPS / "pilot" / cid / "mapbiomas_burned.tif", burned[ys, xs], cb, epsg)
        i = man.index[man.chip_id == cid]
        if len(i):
            i = i[0]
            files = json.loads(man.at[i, "files"]); files["mapbiomas"] = str(fp.relative_to(CHIPS.parent.parent))
            man.at[i, "files"] = json.dumps(files)
            man.at[i, "mapbiomas_burned_frac"] = float(burned[ys, xs].mean())

status = f"ok_gee ({project}, col5.1 mensal 2024)"
man["mapbiomas_fogo_status"] = status
man["sources"] = man["sources"].str.replace(r"MapBiomas:.*$", "MapBiomas:" + status, regex=True)
man.to_csv(PILOT / "manifest_pilot.csv", index=False); man.to_parquet(PILOT / "manifest_pilot.parquet", index=False)
log = json.loads((PILOT / "pilot_log.json").read_text())
for sid, d in summary["sites"].items():
    st = log["sites"][sid]; st["mapbiomas_fogo"] = status
    st["mapbiomas_gee"] = {k: d[k] for k in ("px10m_queimado_janela", "frac_queimado_janela", "iou_mapbiomas_mcd64a1")}
    st.pop("mapbiomas_gee_erro", None)
log["mapbiomas_update"] = summary["run"]
(PILOT / "pilot_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str))
(PILOT / "mapbiomas_pilot_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print(man.groupby("state").agg(chips=("chip_id", "count"), mb=("mapbiomas_burned_frac", "mean"), mcd=("mcd64a1_burned_frac", "mean")))
