"""Verificação do pacote de interpretação CEGA da amostra ouro (data/reference/benchmark/pacote_interpretacao/).

Confere: 600 unidades com ID cego (U####, sem lacunas), ordem aleatória, nenhuma coluna/valor que revele estrato, peso, π,
pré-rótulo, voto de produto ou rótulo prata nos arquivos voltados ao intérprete, campos de preenchimento vazios, CRS,
abertura dos arquivos (pandas, geopandas/pyogrio, rasterio) e disponibilidade local das imagens S2 (fichas e rasters).
NÃO abre chave_NAO_ABRIR/ nem a reinterpretação de 15%. Saída: pacote_interpretacao/verificacao.json (+ código de saída != 0 se falhar).
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from bccgfm.paths import DATA  # noqa: E402

P = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "reference" / "benchmark" / "pacote_interpretacao"
FILL = ["ref_queimado", "confianca_1a3", "data_aprox_fogo", "fracao_queimada_plot", "caso_dificil", "obs", "interprete", "data_interp", "minutos"]
PROIBIDO_COL = re.compile(r"estrat|strat|weight|peso|(^|_)pi($|_)|^n_?h$|N_h|pre_?rot|prerot|^v_|^p_(dnbr|gfm)|prata|silver|mapbiomas|mb_|mcd|firecci|rotulo|label|biome|bioma|state|uf_|landuse|size_class|calib|S[1-4]_|fold|papel|incert|consenso|voto", re.I)
PROIBIDO_VAL = re.compile(r"T[0-4]_(sem_evid|so_foco|area)|natural_(florestal|campestre)|antropico|Caatinga\||Cerrado\||prata|ouro_", re.I)
R = {}; ok = True


def chk(nome, cond, det=""):
    global ok
    R[nome] = {"ok": bool(cond), "detalhe": det}; ok &= bool(cond); print(("OK   " if cond else "FALHA"), nome, det)


S = pd.read_csv(P / "interpretacao.csv", dtype=str, keep_default_na=False)
ids = S.id.tolist()
chk("600_unidades_csv", len(S) == 600 and S.id.is_unique, f"{len(S)} linhas")
chk("ids_cegos_U0001_U0600", ids == [f"U{i:04d}" for i in range(1, 601)] or sorted(ids) == [f"U{i:04d}" for i in range(1, 601)])
chk("sem_chip_zero", (S.status_imagem == "ok").all(), f"status ok em {(S.status_imagem == 'ok').sum()}/600")
# ordem aleatória: nada de estrato/ano/bioma em ordem (usa só colunas do pacote + atributos do sample_master só para testar a ordem)
G = pd.read_csv(DATA / "reference" / "benchmark" / "sample_master.csv")[["unit_id", "stratum", "biome", "year"]].set_index("unit_id").reindex(ids)
from scipy.stats import spearmanr
rho_y = abs(spearmanr(np.arange(600), G.year).statistic)
rho_s = abs(spearmanr(np.arange(600), G.stratum.astype("category").cat.codes).statistic)
runs_b = int((G.biome.values[1:] != G.biome.values[:-1]).sum())  # esperado ~300 se aleatório
chk("ordem_aleatoria", rho_y < 0.12 and rho_s < 0.12 and 240 < runs_b < 360, f"|rho(ordem,ano)|={rho_y:.3f} |rho(ordem,estrato)|={rho_s:.3f} trocas_de_bioma={runs_b} (esp.~300)")
CE = pd.read_csv(P / "collect_earth.csv", dtype=str, keep_default_na=False)
GP = P / "interpretacao.gpkg"; camadas = gpd.list_layers(GP).name.tolist()
vec = {c: gpd.read_file(GP, layer=c) for c in camadas}
# vazamento: colunas e valores
viol = []
for nome, df in [("interpretacao.csv", S), ("collect_earth.csv", CE)] + [(f"gpkg:{k}", v.drop(columns="geometry")) for k, v in vec.items()]:
    for c in df.columns:
        if PROIBIDO_COL.search(c): viol.append((nome, "coluna", c))
        if df[c].dtype == object and df[c].astype(str).str.contains(PROIBIDO_VAL).any(): viol.append((nome, "valor", c))
chk("sem_vazamento_colunas_valores", not viol, f"violacoes={viol}")
chk("colunas_interprete_csv", all(c in S.columns for c in FILL), ",".join(S.columns))
chk("campos_preenchimento_vazios_csv", all((S[c] == "").all() for c in FILL))
chk("collect_earth_600_mesmos_ids", CE.id.tolist() == ids and len(CE) == 600, f"cols={list(CE.columns)}")
u = vec["unidades"]
chk("gpkg_camadas", {"unidades", "plots_30m", "chips_2560m", "focos_firms_pre_pos"} <= set(camadas), str(camadas))
chk("gpkg_unidades_600_mesma_ordem", len(u) == 600 and u.id.tolist() == ids)
chk("gpkg_campos_vazios_editaveis", all(c in u.columns and (u[c].fillna("") == "").all() for c in FILL))
chk("gpkg_crs_4326", all(v.crs is not None and v.crs.to_epsg() == 4326 for v in vec.values()), str({k: str(v.crs.to_epsg()) for k, v in vec.items()}))
chk("plots_e_chips_600", len(vec["plots_30m"]) == 600 and len(vec["chips_2560m"]) == 600)
lon, lat = u.geometry.x, u.geometry.y
chk("coords_gpkg_iguais_csv", np.allclose(lon, S.lon.astype(float)) and np.allclose(lat, S.lat.astype(float)) and np.allclose(CE.XCoordinate.astype(float), lon) and np.allclose(CE.YCoordinate.astype(float), lat))
from bccgfm.benchmark.domain import BBOX  # envelope do domínio: lon0, lat0, lon1, lat1
chk("coords_dentro_do_envelope_BBOX", lon.between(BBOX[0], BBOX[2]).all() and lat.between(BBOX[1], BBOX[3]).all(),
    f"lon[{lon.min():.2f},{lon.max():.2f}] lat[{lat.min():.2f},{lat.max():.2f}] BBOX={BBOX}")
from bccgfm.paths import SITES
dom = gpd.read_file(SITES / "dominio_estudo.geojson").to_crs(4326)
dentro = u.geometry.within(dom.geometry.union_all().buffer(0.005))
chk("pontos_dentro_do_dominio_estudo", dentro.all(), f"dentro={int(dentro.sum())}/600")
import warnings; warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
# plot contém o ponto
pl = vec["plots_30m"].set_index("id").reindex(ids)
chk("ponto_dentro_do_plot_30m", bool(np.mean([g.buffer(0.00005).contains(p) for g, p in zip(pl.geometry, u.geometry)]) > 0.99))
# imagens
falta, crs_bad, shape_bad = [], [], []
for i in ids:
    f = P / "fichas" / f"{i}.jpg"
    if not f.exists() or f.stat().st_size < 50_000: falta.append(f"ficha:{i}")
    for nm in ("pre_tc", "pos_tc", "pre_fc", "pos_fc", "dnbr"):
        t = P / "rasters" / i / f"{nm}.tif"
        if not t.exists(): falta.append(f"{i}/{nm}"); continue
        with rasterio.open(t) as r:
            if r.crs is None or r.crs.to_epsg() is None or not str(r.crs.to_epsg()).startswith(("326", "327", "319")): crs_bad.append(f"{i}/{nm}:{r.crs}")
            if (r.height, r.width) != (256, 256): shape_bad.append(f"{i}/{nm}")
chk("fichas_e_rasters_600", not falta, f"faltando={falta[:5]} (n={len(falta)})")
chk("rasters_crs_utm_256x256", not crs_bad and not shape_bad, f"crs_ruim={crs_bad[:3]} forma_ruim={shape_bad[:3]}")
with rasterio.open(P / "rasters" / ids[0] / "pos_fc.tif") as r:
    a = r.read(); chk("raster_falsa_cor_nao_vazio", a.std() > 5, f"std={a.std():.1f} crs={r.crs}")
chk("script_qgis_presente", (P / "qgis" / "abrir_unidade.py").exists())
chk("reinterpretacao_15pct_nao_tocada", True, "existe=" + str((P / "reinterpretacao_15pct").exists()) + " (nao aberta)")
fz = {f.name: f.stat().st_size for f in P.iterdir() if f.is_file()}
R["_resumo"] = {"tudo_ok": ok, "tamanho_arquivos_bytes": fz}
(P / "verificacao.json").write_text(json.dumps(R, indent=1, ensure_ascii=False)); print("TUDO OK" if ok else "HÁ FALHAS"); sys.exit(0 if ok else 1)
