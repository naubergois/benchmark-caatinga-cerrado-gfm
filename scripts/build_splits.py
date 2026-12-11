"""Manifestos dos 4 splits (ouro + prata), com checagem de vazamento.

Unidade de manifesto: unidade amostral (ouro = avaliação; prata = treino) com o chip de 2,56 km em volta.
Projeção métrica: SIRGAS 2000 / Brazil Polyconic (EPSG:5880).

S1 espacial em blocos: blocos de 50 km; folds 0-4 sorteados POR BLOCO, estratificados pelo domínio
   dominante (UF x bioma) do bloco. Buffer: uma unidade a < 1,28 km (meio chip) + 2 km da borda de um bloco
   vizinho de OUTRO fold fica marcada em S1_buffer_folds (não treina quando esse fold é teste).
S2 temporal: treino 2019-2021, validação 2022 (20% dos blocos), teste 2023-2025. Vazamento espacial entre anos
   é esperado (mesmo lugar, outro ano) e fica registrado em S2_mesmo_local_teste para prata de treino
   cujo chip se sobrepõe a um chip ouro de teste.
S3 inter-bioma: Cerrado->Caatinga e Caatinga->Cerrado; S3_buffer = unidade a < 3,28 km da divisa entre biomas.
S4 leave-one-state-out: MA, PI, CE; S4_buffer = unidade a < 3,28 km de divisa estadual.
Global: prata cujo chip se sobrepõe a qualquer chip ouro (qualquer ano) => sobrepoe_ouro (fora do treino).
Calibração conformal (H4): 30% do ouro por estrato marcado calib_conformal=1 (sorteio fixo); o resto é teste.
Saídas: data/benchmark/splits/{manifest_unidades.parquet, S1..S4 *.csv.gz, resumo_splits.json}
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.benchmark.domain import load_domain  # noqa: E402
from bccgfm.paths import DATA  # noqa: E402

REF = DATA / "reference" / "benchmark"; OUT = DATA / "benchmark" / "splits"; OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261210; BLOCK = 50_000; BUF = 2_000; HALF = 1_280
rng = np.random.default_rng(SEED)
gold = pd.read_csv(REF / "sample_master.csv")
silver = pd.read_parquet(REF / "prerotulos_prata.parquet") if (REF / "prerotulos_prata.parquet").exists() else pd.read_parquet(REF / "pool_prata.parquet")
pr = pd.read_parquet(REF / "prata.parquet")[["unit_id", "rotulo_prata"]] if (REF / "prata.parquet").exists() else None
chipsel = pd.read_csv(REF / "prata_chips_selecionados.csv").unit_id if (REF / "prata_chips_selecionados.csv").exists() else []
cols = ["unit_id", "lon", "lat", "year", "state", "biome", "landuse", "size_class", "stratum"]
U = pd.concat([gold[cols + ["lote"]].assign(papel="ouro"), silver[cols].assign(papel="prata")], ignore_index=True)
if pr is not None:
    U = U.merge(pr, on="unit_id", how="left")
U["tem_chip"] = (U.papel == "ouro") | U.unit_id.isin(set(chipsel))
tr = Transformer.from_crs(4326, 5880, always_xy=True)
U["x"], U["y"] = tr.transform(U.lon.to_numpy(), U.lat.to_numpy())
U["bx"] = np.floor(U.x / BLOCK).astype(int); U["by"] = np.floor(U.y / BLOCK).astype(int)
U["block"] = U.bx.astype(str) + "_" + U.by.astype(str)
U["dominio"] = U.state + "_" + U.biome

# ---- S1: folds por bloco, estratificados pelo domínio dominante
blk = U.groupby("block").agg(dom=("dominio", lambda s: s.value_counts().index[0])).reset_index()
blk["S1_fold"] = -1
for dom, g in blk.groupby("dom"):
    idx = rng.permutation(g.index.to_numpy())
    start = int(rng.integers(5))
    blk.loc[idx, "S1_fold"] = [(start + i) % 5 for i in range(len(idx))]
fold_of = dict(zip(blk.block, blk.S1_fold))
U["S1_fold"] = U.block.map(fold_of)
# buffer: distância às 4 bordas do bloco; se o vizinho daquele lado tem outro fold => conflito
lim = HALF + BUF
conf = []
for r in U.itertuples():
    fx = r.x - r.bx * BLOCK; fy = r.y - r.by * BLOCK; s = set()
    for (dx, dy, dist) in [(-1, 0, fx), (1, 0, BLOCK - fx), (0, -1, fy), (0, 1, BLOCK - fy)]:
        if dist < lim:
            nb = f"{r.bx + dx}_{r.by + dy}"
            f = fold_of.get(nb)
            if f is not None and f != r.S1_fold:
                s.add(int(f))
    conf.append(",".join(map(str, sorted(s))))
U["S1_buffer_folds"] = conf

# ---- sobreposição de chips prata x ouro
G = U[U.papel == "ouro"]
tree = cKDTree(np.c_[G.x, G.y])
d, j = tree.query(np.c_[U.x, U.y], p=np.inf)
U["sobrepoe_ouro"] = (U.papel == "prata") & (d < 2 * HALF)
# S2: prata de treino cujo chip sobrepõe chip ouro de TESTE (2023-2025)
GT = G[G.year >= 2023]
dt = cKDTree(np.c_[GT.x, GT.y]).query(np.c_[U.x, U.y], p=np.inf)[0] if len(GT) else np.full(len(U), np.inf)
U["S2_mesmo_local_teste"] = (U.papel == "prata") & (U.year <= 2022) & (dt < 2 * HALF)
val_blocks = set(rng.choice(blk.block, size=int(round(0.2 * len(blk))), replace=False))
U["S2_papel"] = np.select([U.year <= 2021, (U.year == 2022) & U.block.isin(val_blocks), U.year == 2022, U.year >= 2023],
                          ["treino", "validacao", "treino", "teste"], default="fora")

# ---- S3/S4: distância a divisas internas (bioma e UF)
D = load_domain().to_crs(5880)
def internal_border(by):
    parts = D.dissolve(by=by).geometry
    lines = []
    for i, a in enumerate(parts):
        for b in list(parts)[i + 1:]:
            x = a.boundary.intersection(b.boundary)
            if not x.is_empty:
                lines.append(x)
    return gpd.GeoSeries(lines, crs=5880).union_all() if lines else None
pts = gpd.GeoSeries(gpd.points_from_xy(U.x, U.y), crs=5880)
for name, by in (("S3", "biome"), ("S4", "state")):
    ln = internal_border(by)
    U[f"{name}_dist_divisa_km"] = (pts.distance(ln) / 1000).round(2) if ln is not None else np.inf
    U[f"{name}_buffer"] = U[f"{name}_dist_divisa_km"] < lim / 1000

# ---- calibração conformal: 30% do ouro por estrato
U["calib_conformal"] = 0
for h, g in U[U.papel == "ouro"].groupby("stratum"):
    k = int(round(0.3 * len(g)))
    U.loc[g.sample(n=k, random_state=int(rng.integers(1e9))).index, "calib_conformal"] = 1

keep = ["unit_id", "papel", "lote", "rotulo_prata", "tem_chip", "lon", "lat", "year", "state", "biome", "landuse",
        "size_class", "stratum", "block", "S1_fold", "S1_buffer_folds", "sobrepoe_ouro", "S2_papel",
        "S2_mesmo_local_teste", "S3_dist_divisa_km", "S3_buffer", "S4_dist_divisa_km", "S4_buffer", "calib_conformal"]
M = U[[c for c in keep if c in U]]
M.to_parquet(OUT / "manifest_unidades.parquet", index=False)

trainable = (M.papel == "prata") & ~M.sobrepoe_ouro & (M.get("rotulo_prata", pd.Series(0, index=M.index)).fillna(-1) >= 0)
# S1: uma coluna de papel por fold
s1 = M[["unit_id", "papel", "year", "block", "S1_fold", "S1_buffer_folds"]].copy()
for k in range(5):
    test = (M.papel == "ouro") & (M.S1_fold == k)
    tr_ = trainable & (M.S1_fold != k) & ~M.S1_buffer_folds.str.contains(str(k))
    s1[f"fold{k}"] = np.select([test, tr_], ["teste", "treino"], "fora")
s1.to_csv(OUT / "S1_espacial_blocos.csv.gz", index=False)
s2 = M[["unit_id", "papel", "year", "block", "S2_papel", "S2_mesmo_local_teste"]].copy()
s2["papel_split"] = np.select([(M.papel == "ouro") & (M.S2_papel == "teste"), (M.papel == "ouro") & (M.S2_papel == "validacao"),
                               trainable & M.S2_papel.isin(["treino"]) , trainable & (M.S2_papel == "validacao")],
                              ["teste", "validacao_ouro", "treino", "validacao"], "fora")
s2.to_csv(OUT / "S2_temporal.csv.gz", index=False)
s3 = M[["unit_id", "papel", "year", "biome", "S3_dist_divisa_km", "S3_buffer", "calib_conformal"]].copy()
for src_, dst in (("Cerrado", "Caatinga"), ("Caatinga", "Cerrado")):
    test = (M.papel == "ouro") & (M.biome == dst)
    s3[f"{src_}_para_{dst}"] = np.select([test & (M.calib_conformal == 1), test, trainable & (M.biome == src_) & ~M.S3_buffer],
                                         ["calibracao_destino", "teste", "treino"], "fora")
s3.to_csv(OUT / "S3_inter_bioma.csv.gz", index=False)
s4 = M[["unit_id", "papel", "year", "state", "S4_dist_divisa_km", "S4_buffer"]].copy()
for uf in ("MA", "PI", "CE"):
    test = (M.papel == "ouro") & (M.state == uf)
    s4[f"fora_{uf}"] = np.select([test, trainable & (M.state != uf) & ~M.S4_buffer], ["teste", "treino"], "fora")
s4.to_csv(OUT / "S4_leave_one_state_out.csv.gz", index=False)

# ---- checagens de vazamento
chk = {}
for k in range(5):
    te = M[(s1[f"fold{k}"] == "teste")]; trn = M[(s1[f"fold{k}"] == "treino")]
    if len(te) and len(trn):
        dd = cKDTree(np.c_[U.loc[te.index, "x"], U.loc[te.index, "y"]]).query(np.c_[U.loc[trn.index, "x"], U.loc[trn.index, "y"]], p=np.inf)[0]
        chk[f"S1_fold{k}"] = {"teste": len(te), "treino": len(trn), "min_dist_chip_km": round(float(dd.min()) / 1000, 2),
                              "chips_sobrepostos": int((dd < 2 * HALF).sum())}
chk["S2"] = s2.papel_split.value_counts().to_dict()
chk["S2_prata_treino_mesmo_local_teste"] = int((s2.papel_split.eq("treino") & s2.S2_mesmo_local_teste).sum())
for c in ("Cerrado_para_Caatinga", "Caatinga_para_Cerrado"):
    chk["S3_" + c] = s3[c].value_counts().to_dict()
for uf in ("MA", "PI", "CE"):
    chk["S4_fora_" + uf] = s4[f"fora_{uf}"].value_counts().to_dict()
chk["prata_sobrepoe_ouro"] = int(M.sobrepoe_ouro.sum())
chk["blocos"] = int(len(blk)); chk["ouro_por_fold_S1"] = M[M.papel == "ouro"].S1_fold.value_counts().sort_index().to_dict()
(OUT / "resumo_splits.json").write_text(json.dumps(chk, indent=1, ensure_ascii=False, default=int))
print(json.dumps(chk, indent=1, ensure_ascii=False, default=int))
