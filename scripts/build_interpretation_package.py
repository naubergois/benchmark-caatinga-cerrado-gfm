"""Pacote de interpretação CEGO da amostra ouro (QGIS + Collect Earth) e da reinterpretação de 15%.

Saída: data/reference/benchmark/pacote_interpretacao/
  LEIA-ME.md, interpretacao_ouro.gpkg (unidades, plots, chips, focos_firms), interpretacao_ouro.csv,
  collect_earth_ouro.csv, fichas/<ID>.jpg, rasters/<ID>/{pre_tc,pos_tc,pre_fc,pos_fc}.tif + dnbr.tif,
  qgis/abrir_unidade.py, reinterpretacao_15pct/ (mesma estrutura, IDs R0001..., ordem embaralhada)
Chave R->U em data/reference/benchmark/chave_NAO_ABRIR/ (fora do pacote).
O intérprete NÃO vê estrato, peso, lote de evidência, pré-rótulo nem produto (MapBiomas/MCD64A1/FireCCI).
Também gera fichas da FILA DE REVISÃO do pool prata (se existir), em pacote_revisao_prata/.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from pyproj import Transformer  # noqa: E402
from shapely.geometry import box  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.benchmark.quicklook import cloud_mask, nbr, read_chip, rgb  # noqa: E402
from bccgfm.paths import CHIPS, DATA, INTERIM, RAW  # noqa: E402
from bccgfm.reference.review_queue import blind_reinterpretation  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--which", default="ouro", choices=["ouro", "fila"])
ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", default=None)
ap.add_argument("--sem-reint", action="store_true",
                help="NAO gera a reinterpretacao de 15%% nem escreve/sobrescreve a chave (usar na 1a passada; a reinterpretacao so sai >= 2 semanas depois)")
a = ap.parse_args()
REF = DATA / "reference" / "benchmark"
INTERP_COLS = ["ref_queimado", "confianca_1a3", "data_aprox_fogo", "fracao_queimada_plot", "caso_dificil", "obs",
               "interprete", "data_interp", "minutos"]
_firms_cache = {}


def firms_year(year):
    if year not in _firms_cache:
        fs = []
        for s in ("viirs-snpp", "modis"):
            p = RAW / "firms" / "domain" / f"{s}_{year}.parquet"
            if p.exists():
                d = pd.read_parquet(p); d["sensor"] = s; fs.append(d)
        _firms_cache[year] = pd.concat(fs, ignore_index=True)
    return _firms_cache[year]


def draw_box(ax, r0, c0, n, color, lw=1.2):
    ax.add_patch(mpatches.Rectangle((c0 - 0.5, r0 - 0.5), n, n, fill=False, ec=color, lw=lw))


def ficha(uid_show, meta, d_pre, d_post, firms_pts, out_jpg):
    pre, opre, _, _ = d_pre; post, opost, _, _ = d_post
    tc0, tc1, fc0, fc1 = rgb(pre, opre, "tc"), rgb(post, opost, "tc"), rgb(pre, opre, "fc"), rgb(post, opost, "fc")
    dn = nbr(pre, opre) - nbr(post, opost)
    z = slice(96, 160)  # zoom 64 px = 640 m
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.6), dpi=80)
    ctx = [(tc0, "pré · cor natural"), (tc1, "pós · cor natural"), (fc0, "pré · falsa-cor SWIR (B12/B8A/B4)"),
           (fc1, "pós · falsa-cor SWIR + focos")]
    for ax, (im, t) in zip(axs[0], ctx):
        ax.imshow(im, interpolation="nearest"); ax.set_title(t + " · 2,56 km", fontsize=9)
        draw_box(ax, 96, 96, 64, "yellow", 0.8); draw_box(ax, 127, 127, 3, "red", 1.0)
    zz = [(tc0[z, z], "ZOOM pré · cor natural"), (tc1[z, z], "ZOOM pós · cor natural"),
          (fc1[z, z], "ZOOM pós · falsa-cor SWIR")]
    for ax, (im, t) in zip(axs[1][:3], zz):
        ax.imshow(im, interpolation="nearest"); ax.set_title(t + " · 640 m", fontsize=9)
        draw_box(ax, 31, 31, 3, "red", 1.6)
    ax = axs[1][3]; m = ax.imshow(dn[z, z], cmap="RdYlGn_r", vmin=-0.2, vmax=0.6, interpolation="nearest")
    ax.set_title("ZOOM dNBR (pré − pós) · 640 m", fontsize=9); draw_box(ax, 31, 31, 3, "black", 1.6)
    plt.colorbar(m, ax=ax, fraction=0.046)
    for k, (axx, cm) in enumerate([(axs[0][0], cloud_mask(pre)), (axs[0][1], cloud_mask(post))]):
        if cm.any():
            ov = np.zeros(cm.shape + (4,)); ov[cm] = [0, 1, 1, 0.35]; axx.imshow(ov)
    # focos FIRMS (pixel do chip)
    for _, f in firms_pts.iterrows():
        mk = "o" if f.sensor == "viirs-snpp" else "s"
        axs[0][3].plot(f.col, f.row, mk, mfc="none", mec="white", ms=6 if mk == "o" else 9, mew=1.2)
        if 96 <= f.row < 160 and 96 <= f.col < 160:
            axs[1][2].plot(f.col - 96, f.row - 96, mk, mfc="none", mec="white", ms=10, mew=1.5)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    nf = len(firms_pts)
    near = f"{firms_pts.dist_m.min():.0f} m em {firms_pts.acq_date.min():%d/%m}" if nf else "nenhum"
    fig.suptitle(f"{uid_show}  ·  ano {meta['year']}  ·  pré {meta['s2_pre']['date']}  ·  pós {meta['s2_post']['date']}  ·  "
                 f"plot 30 m = quadrado vermelho\nfocos FIRMS no chip entre pré e pós: {nf} (mais próximo do plot: {near})  ·  "
                 "○ VIIRS 375 m  □ MODIS 1 km  ·  ciano = nuvem/sombra (SCL)  ·  amarelo = área do zoom", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out_jpg, format="jpg", pil_kwargs={"quality": 88}); plt.close(fig)
    return nf, near


def write_rgb(path, im, prof):
    p = dict(driver="GTiff", height=im.shape[0], width=im.shape[1], count=3, dtype="uint8", crs=prof["crs"],
             transform=prof["transform"], compress="deflate", tiled=True, blockxsize=256, blockysize=256, photometric="RGB")
    with rasterio.open(path, "w", **p) as d:
        d.write(np.moveaxis(im, -1, 0))


def build(units, outdir, id_col, show_ids, lotes=None):
    if len(units) == 0:
        return pd.DataFrame()
    (outdir / "fichas").mkdir(parents=True, exist_ok=True); (outdir / "rasters").mkdir(exist_ok=True)
    rows, plots, chips, fpts = [], [], [], []
    for (_, u), sid in zip(units.iterrows(), show_ids):
        lf = INTERIM / "chips_log" / f"{u[id_col]}.json"
        meta = json.loads(lf.read_text()) if lf.exists() else {"status": "ausente"}
        base = {"id": sid, "lon": u.lon, "lat": u.lat, "ano": int(u.year)}
        if lotes is not None:
            base["lote"] = int(u[lotes])
        if meta.get("status") != "ok":
            rows.append({**base, "date_pre": "", "date_post": "", "status_imagem": "sem_chip", "ficha": ""}); continue
        cdir = CHIPS / "benchmark" / u[id_col]
        d_pre, d_post = read_chip(cdir / "s2_pre.tif"), read_chip(cdir / "s2_post.tif")
        epsg = meta["epsg"]; b = meta["bounds_utm"]; prof = d_pre[3]
        F = firms_year(int(u.year))
        F = F[(F.acq_date >= meta["s2_pre"]["date"]) & (F.acq_date <= meta["s2_post"]["date"])]
        w = Transformer.from_crs(epsg, 4326, always_xy=True)
        lo0, la0 = w.transform(b[0], b[1]); lo1, la1 = w.transform(b[2], b[3])
        F = F[F.longitude.between(lo0 - .01, lo1 + .01) & F.latitude.between(la0 - .01, la1 + .01)].copy()
        if len(F):
            fx, fy = Transformer.from_crs(4326, epsg, always_xy=True).transform(F.longitude.to_numpy(), F.latitude.to_numpy())
            F["col"] = (fx - b[0]) / 10 - 0.5; F["row"] = (b[3] - fy) / 10 - 0.5
            cx, cy = b[0] + 1285, b[3] - 1285
            F["dist_m"] = np.hypot(fx - cx, fy - cy)
            F = F[F.col.between(0, 255) & F.row.between(0, 255)]
        else:
            F = F.assign(col=[], row=[], dist_m=[])
        nf, near = ficha(sid, meta, d_pre, d_post, F, outdir / "fichas" / f"{sid}.jpg")
        rd = outdir / "rasters" / sid; rd.mkdir(exist_ok=True)
        for tag, dd in (("pre", d_pre), ("pos", d_post)):
            write_rgb(rd / f"{tag}_tc.tif", rgb(dd[0], dd[1], "tc"), prof); write_rgb(rd / f"{tag}_fc.tif", rgb(dd[0], dd[1], "fc"), prof)
        dn = (nbr(*d_pre[:2]) - nbr(*d_post[:2])).astype("float32")
        with rasterio.open(rd / "dnbr.tif", "w", driver="GTiff", height=256, width=256, count=1, dtype="float32",
                           crs=prof["crs"], transform=prof["transform"], compress="deflate", nodata=np.nan) as dst:
            dst.write(dn, 1)
        rows.append({**base, "date_pre": meta["s2_pre"]["date"], "date_post": meta["s2_post"]["date"],
                     "status_imagem": "ok", "focos_chip_pre_pos": nf, "foco_mais_proximo": near,
                     "ficha": f"fichas/{sid}.jpg", "rasters": f"rasters/{sid}/"})
        # polígono do plot (3x3 px) e do chip, em WGS84
        x0 = b[0] + 1270; y1 = b[3] - 1270
        plots.append({"id": sid, "geometry": box(*w.transform(x0, y1 - 30), *w.transform(x0 + 30, y1))})
        chips.append({"id": sid, "geometry": box(lo0, la0, lo1, la1)})
        for _, f in F.iterrows():
            fpts.append({"id_unidade": sid, "sensor": f.sensor, "data": str(f.acq_date.date()), "hora": int(f.acq_time),
                         "confianca": str(f.confidence), "frp": float(f.frp), "dist_m": round(float(f.dist_m)),
                         "geometry": gpd.points_from_xy([f.longitude], [f.latitude])[0]})
    S = pd.DataFrame(rows)
    for c in INTERP_COLS:
        S[c] = ""
    S.to_csv(outdir / "interpretacao.csv", index=False)
    g = outdir / "interpretacao.gpkg"
    if g.exists():
        g.unlink()
    gpd.GeoDataFrame(S, geometry=gpd.points_from_xy(S.lon, S.lat), crs=4326).to_file(g, layer="unidades", driver="GPKG")
    if plots:
        gpd.GeoDataFrame(plots, crs=4326).to_file(g, layer="plots_30m", driver="GPKG")
        gpd.GeoDataFrame(chips, crs=4326).to_file(g, layer="chips_2560m", driver="GPKG")
    if fpts:
        gpd.GeoDataFrame(fpts, crs=4326).to_file(g, layer="focos_firms_pre_pos", driver="GPKG")
    ce = pd.DataFrame({"id": S.id, "YCoordinate": S.lat, "XCoordinate": S.lon, "ano": S.ano, "date_pre": S.date_pre,
                       "date_post": S.date_post, "ficha": S.ficha})
    ce.to_csv(outdir / "collect_earth.csv", index=False)
    (outdir / "qgis").mkdir(exist_ok=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "src" / "bccgfm" / "benchmark" / "qgis_abrir_unidade.py",
                outdir / "qgis" / "abrir_unidade.py")
    return S


if a.which == "ouro":
    gold = pd.read_csv(REF / "sample_master.csv")
    if a.limit:
        gold = gold.head(a.limit)
    P = Path(a.out) if a.out else REF / "pacote_interpretacao"
    S = build(gold, P, "unit_id", gold.unit_id.tolist(), lotes="lote")
    if a.sem_reint:
        print("ouro:", len(S), "ok:", int((S.status_imagem == "ok").sum()), "| reinterpretação e chave NÃO tocadas (--sem-reint)")
    else:
        reint, key = blind_reinterpretation(gold, frac=0.15, seed=20261211)
        R = build(reint, P / "reinterpretacao_15pct", "unit_id", reint.reint_id.tolist())
        kd = REF / "chave_NAO_ABRIR"; kd.mkdir(exist_ok=True)
        key.to_csv(kd / "reinterpretacao_chave.csv", index=False)
        print("ouro:", len(S), "ok:", int((S.status_imagem == "ok").sum()), "| reinterpretação:", len(R))
else:
    q = pd.read_csv(REF / "fila_revisao.csv")
    S = build(q, REF / "pacote_revisao_prata", "unit_id", q.unit_id.tolist())
    print("fila:", len(S), "ok:", int((S.status_imagem == "ok").sum()))
