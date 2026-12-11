"""Sorteio da amostra OURO (450-600) e do POOL PRATA do benchmark completo, a partir do quadro do EE.

Desenho (ver PROTOCOLO.md §11):
- População U = células MapBiomas de 30 m x ano (2019-2025) no domínio, sem água/urbano/não vegetado.
- Estrato h = bioma x uso x classe de tamanho (código por supercélula de 3x3 células; N_h = 9 * M_h).
- Ouro: SRS sem reposição de n_h SUPERCÉLULAS por estrato (hipergeométrica multivariada sobre as células
  ano x tile x UF com os M exatos; dentro da célula, subamostra aleatória da pré-amostra SRS do EE) e
  1 das 9 células de 30 m sorteada dentro de cada supercélula => pi_i = n_h / N_h, peso = N_h / n_h.
- Lotes: lote 1 (450) é uma subamostra aleatória estratificada do ouro (válida sozinha); lote 2 completa 600.
- Prata: mesmo procedimento com outra alocação, fora das supercélulas ouro. Prata só treina.
Saídas: data/reference/benchmark/{sample_master.csv,.gpkg; estratos.csv; pool_prata.parquet; resumo_sorteio.json}
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.benchmark.strata import CELL_DEG, SUPERCELL, decode, stratum_of  # noqa: E402
from bccgfm.paths import DATA, INTERIM  # noqa: E402
from bccgfm.reference.sampling import allocate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=600); ap.add_argument("--n-lote1", type=int, default=450)
ap.add_argument("--n-min", type=int, default=12); ap.add_argument("--n-min-lote1", type=int, default=9)
ap.add_argument("--silver", type=int, default=24000); ap.add_argument("--silver-min", type=int, default=200)
ap.add_argument("--seed", type=int, default=20261210)
a = ap.parse_args()
assert 450 <= a.n <= 600
rng = np.random.default_rng(a.seed)
out = DATA / "reference" / "benchmark"; out.mkdir(parents=True, exist_ok=True)

files = sorted((INTERIM / "frame").glob("*.json"))
cells = []  # (year, tile, code) -> M
pres = {}
for f in files:
    d = json.loads(f.read_text())
    for k, m in d["hist"].items():
        if k == "null":
            continue
        cells.append({"year": d["year"], "tile_id": d["tile_id"], "code": int(k), "M_hist": int(m), "K": d["k"]})
    s = pd.DataFrame(d["sample"])
    if len(s):
        s["year"] = d["year"]; s["tile_id"] = d["tile_id"]
        for code, g in s.groupby("code"):
            pres[(d["year"], d["tile_id"], int(code))] = g.sample(frac=1, random_state=int(rng.integers(1e9)))
C = pd.DataFrame(cells)
C["stratum"] = C.code.map(stratum_of)
C["avail"] = [len(pres.get((r.year, r.tile_id, r.code), [])) for r in C.itertuples()]
# Célula com pré-amostra < K foi ENUMERADA por completo no sorteio do EE: o M dessa célula é a contagem
# enumerada (o histograma e a amostra são chamadas separadas e o connectedPixelCount do EE varia ~0,5% na
# borda de tiles). Células saturadas (= K) usam o M do histograma.
C["M"] = np.where(C.avail < C.K, C.avail, C.M_hist)
print("diferença |M_hist - M| / M_hist nas células enumeradas:", float((C.M_hist - C.M).abs().sum() / C.M_hist.sum()))
print("arquivos do quadro:", len(files), "células:", len(C))
M_h = C.groupby("stratum").M.sum()
N_h = (M_h * SUPERCELL).astype("int64")


def hyper(sub: pd.DataFrame, n: int, colors_col: str):
    colors = sub[colors_col].to_numpy().astype("int64")
    n = int(min(n, colors.sum()))
    return rng.multivariate_hypergeometric(colors, n) if n > 0 else np.zeros(len(sub), int)


def take(sub, alloc, used, papel):
    rows, short = [], 0
    for (r, k) in zip(sub.itertuples(), alloc):
        if k == 0:
            continue
        key = (r.year, r.tile_id, r.code)
        p = pres.get(key)
        start = used[key]
        got = p.iloc[start:start + k] if p is not None else pd.DataFrame()
        short += k - len(got); used[key] += len(got)
        if len(got):
            rows.append(got.assign(papel=papel))
    return rows, short


used = defaultdict(int)
# ---- OURO
n_h = allocate(N_h.to_dict(), a.n, a.n_min)
gold_rows, gold_short = [], {}
for h, n in n_h.items():
    sub = C[C.stratum == h].reset_index(drop=True)
    al = hyper(sub, n, "M")
    rws, sh = take(sub, al, used, "ouro"); gold_rows += rws; gold_short[h] = sh
gold = pd.concat(gold_rows, ignore_index=True)
assert sum(gold_short.values()) == 0, gold_short
# ---- PRATA (fora das supercélulas ouro: a pré-amostra é sem reposição, então não repete)
s_h = allocate(N_h.to_dict(), a.silver, a.silver_min)
sil_rows, sil_short = [], {}
for h, n in s_h.items():
    sub = C[C.stratum == h].reset_index(drop=True)
    sub["M_rest"] = sub.M - [used[(r.year, r.tile_id, r.code)] for r in sub.itertuples()]
    al = hyper(sub, n, "M_rest")
    rws, sh = take(sub, al, used, "prata_candidato"); sil_rows += rws; sil_short[h] = sh
silver = pd.concat(sil_rows, ignore_index=True)


def finish(df):
    # 1 das 9 células de 30 m dentro da supercélula (o EE devolve o centro da supercélula)
    dx = rng.integers(-1, 2, len(df)); dy = rng.integers(-1, 2, len(df))
    df["lon_supercel"], df["lat_supercel"] = df.lon, df.lat
    df["lon"] = df.lon + dx * CELL_DEG; df["lat"] = df.lat + dy * CELL_DEG
    dec = pd.DataFrame([decode(c) for c in df.code])
    df = pd.concat([df.reset_index(drop=True), dec], axis=1)
    df["stratum"] = df.code.map(stratum_of)
    df["area_ha_unit"] = (CELL_DEG * 111320.0) ** 2 * np.cos(np.radians(df.lat)) / 1e4
    return df


gold = finish(gold); silver = finish(silver)
gold["N_h"] = gold.stratum.map(N_h); gold["n_h"] = gold.stratum.map(n_h)
gold["pi"] = gold.n_h / gold.N_h; gold["weight"] = gold.N_h / gold.n_h
# lote 1: subamostra estratificada aleatória (SRS de SRS) com alocação própria
n1 = allocate({h: n_h[h] for h in n_h}, a.n_lote1, a.n_min_lote1)
gold["lote"] = 2
for h, g in gold.groupby("stratum"):
    gold.loc[g.sample(n=min(n1[h], len(g)), random_state=int(rng.integers(1e9))).index, "lote"] = 1
gold["n_h_lote1"] = gold.stratum.map(n1); gold["pi_lote1"] = gold.n_h_lote1 / gold.N_h
gold["weight_lote1"] = np.where(gold.lote == 1, gold.N_h / gold.n_h_lote1, np.nan)
gold = gold.sample(frac=1, random_state=a.seed).reset_index(drop=True)  # ordem aleatória
gold["unit_id"] = [f"U{i:04d}" for i in range(1, len(gold) + 1)]
silver["s_h"] = silver.stratum.map(s_h)
silver["N_h"] = silver.stratum.map(N_h)
silver["n_obtido_h"] = silver.stratum.map(silver.stratum.value_counts())
silver["pi_prata"] = silver.n_obtido_h / silver.N_h
silver = silver.sample(frac=1, random_state=a.seed + 1).reset_index(drop=True)
silver["unit_id"] = [f"S{i:06d}" for i in range(1, len(silver) + 1)]
for df in (gold, silver):
    df["date_pre_janela"] = df.year.astype(str) + "-06-01/" + df.year.astype(str) + "-07-15"
    df["date_post_janela"] = df.year.astype(str) + "-10-15/" + df.year.astype(str) + "-11-30"

tab = pd.DataFrame({"N_h": N_h, "M_supercel": M_h}).join(pd.Series(n_h, name="n_h")).join(pd.Series(n1, name="n_h_lote1"))
tab = tab.join(pd.Series(s_h, name="prata_alocado")).join(silver.stratum.value_counts().rename("prata_obtido")).fillna(0)
tab["pi_h"] = tab.n_h / tab.N_h; tab["peso"] = tab.N_h / tab.n_h.replace(0, np.nan)
tab["area_ha"] = tab.N_h * 0.09; tab["W_h"] = tab.N_h / tab.N_h.sum()
tab.index.name = "stratum"; tab.to_csv(out / "estratos.csv")
gold.to_csv(out / "sample_master.csv", index=False)
silver.to_parquet(out / "pool_prata.parquet", index=False)
res = {"arquivos_quadro": len(files), "N_total_unidades_30m": int(N_h.sum()), "estratos": int((N_h > 0).sum()),
       "ouro": len(gold), "ouro_lote1": int((gold.lote == 1).sum()), "prata_pool": len(silver),
       "prata_falta_por_estrato": {k: int(v) for k, v in sil_short.items() if v}, "seed": a.seed}
(out / "resumo_sorteio.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(tab.to_string()); print(json.dumps(res, indent=1, ensure_ascii=False))
