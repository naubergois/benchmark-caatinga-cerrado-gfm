import json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
import rodar_nota_conformal as R

t0 = time.time()
REF = R.ROOT / "data/reference/benchmark"
G = pd.read_csv(REF / "sample_master.csv")[["unit_id", "stratum"]]
Mi = pd.read_parquet(R.ROOT / "data/benchmark/splits/manifest_unidades.parquet")[["unit_id", "calib_conformal", "block", "size_class"]]
L = pd.read_csv(R.ROOT / "eval/referencia_ia_final/referencia_ia_final_600.csv", dtype=str, keep_default_na=False)
L = L.rename(columns={"id": "unit_id"})
V = G.merge(Mi, on="unit_id", how="left").merge(L[["unit_id", "ref_queimado"]], on="unit_id", how="left")
V["y_ref"] = pd.to_numeric(V["ref_queimado"].str.strip().str.upper(), errors="coerce")
V = V.dropna(subset=["y_ref"]).copy()
V["y_ref"] = V["y_ref"].astype(int)
cal = V["calib_conformal"].eq(1).to_numpy(); te = ~cal
print(f"Ancora IA: n_cal={cal.sum()} pos_cal={V.loc[cal,'y_ref'].sum()} n_teste={te.sum()} pos_teste={V.loc[te,'y_ref'].sum()}")

pub = pd.read_csv(R.ROOT / "eval/referencia_ia_final/fase5_conformal/conformal_ouro_calib.csv")
arows, diffs = [], []
for pfile in sorted((R.ROOT / "data/interim/predicoes_ouro").glob("*__ball.json")):
    r = json.loads(pfile.read_text())
    modelo = r["modelo"]
    if modelo == "dnbr": continue
    pmap = dict(zip(r["unit_ids"], r["prob"]))
    p_all = np.array([pmap.get(u, np.nan) for u in V["unit_id"]], float)
    ok = ~np.isnan(p_all)
    cmask, tmask = cal & ok, te & ok
    pc, yc = p_all[cmask], V.loc[cmask, "y_ref"].to_numpy()
    pt, yt = p_all[tmask], V.loc[tmask, "y_ref"].to_numpy()
    gc, gt = list(V.loc[cmask, "size_class"]), list(V.loc[tmask, "size_class"])
    bc, bt = V.loc[cmask, "block"].astype(str).to_numpy(), V.loc[tmask, "block"].astype(str).to_numpy()
    for nivel in R.NIVS:
        for met in R.METODOS:
            c0, c1 = R.predict_sets(met, pc, yc, gc, bc, pt, gt, nivel)
            m = R.metrics_sets(c0, c1, yt)
            c1bool = np.where(yt == 1, c1, c0)
            k1, n1 = int(c1bool[yt == 1].sum()), int((yt == 1).sum())
            ci = binomtest(k1, n1).proportion_ci(confidence_level=0.95)
            lo_bb, hi_bb = R.bloco_boot_ci(c1bool[yt == 1].reshape(1, -1), yt[yt == 1], bt[yt == 1]) if n1 else (np.nan, np.nan)
            arows.append({"modelo": modelo, "metodo": met, "nivel_nominal": nivel, "pos_cal": int(yc.sum()), "n_cal": int(len(yc)),
                "n_teste": int(len(yt)), "pos_teste": int((yt == 1).sum()), "cobertura_geral": round(m["cov_geral"], 4),
                "cobertura_classe1": round(m["cov_classe1"], 4) if n1 else np.nan,
                "ic95_wilson_lo": round(ci.low, 4) if n1 else np.nan, "ic95_wilson_hi": round(ci.high, 4) if n1 else np.nan,
                "ic95_bloco50km_lo": round(lo_bb, 4), "ic95_bloco50km_hi": round(hi_bb, 4),
                "tamanho_medio": round(m["size_medio"], 4), "frac_vazios": round(m["frac_vazios"], 4),
                "rotulo_referencia": "referencia IA, NAO e ouro humano"})
adf = pd.DataFrame(arows)
adf.to_csv("ancora_referencia_ia.csv", index=False)
for r in adf.itertuples():
    if r.metodo in ("split_lac", "mondrian_classe") and abs(r.nivel_nominal - 0.90) < 1e-6:
        q = pub[(pub.modelo == r.modelo) & (pub.metodo == ("mapie_split_lac" if r.metodo == "split_lac" else "mondrian_classe")) & (pub.nivel_nominal.round(2) == 0.90) & (pub.grupo == "geral")]
        if len(q): diffs.append(abs(float(q.iloc[0].cobertura) - r.cobertura_geral))
print("max diff replicacao:", max(diffs) if diffs else None)

# Avalia hipoteses H1 e H2 na Parte 1 (nominal 0.90, S1)
df = pd.read_csv("tabela_cobertura_por_pos_cal.csv")
s1 = df[(df.split == "S1") & (np.isclose(df.nivel_nominal, 0.90))]
h_rows = []
for met in R.METODOS:
    sub = s1[s1.metodo == met]
    n3_ok = sum(sub[sub.pos_cal <= 3].groupby("fold")["ic_contem_nominal"].max() >= 1)
    # H1: nenhum fold com pos_cal<=3? ou media por pos_cal<=3? Definicao do pre-registro: para pos_cal<=3, nenhum estimador atinge IC contendo nominal em >=4/5 folds.
    # Avaliamos por k exato em {1,2,3} e tambem media das coberturas por fold para pos_cal<=3:
    by_k_folds = {k: int(sub[sub.pos_cal == k].groupby("fold")["ic_contem_nominal"].max().sum()) for k in (1, 2, 3)}
    # Interpretacao mais estrita: conta folds onde TODOS os k=1,2,3 tem IC contendo nominal (e media k<=3 contem nominal)
    mean_k13 = sub[sub.pos_cal <= 3].groupby(["fold", "pos_cal"])["cobertura_classe1_media"].mean().groupby("fold").mean()
    h1_folds_estrito = sum(by_k_folds.values())  # total (fold,k) pares
    h2_part = sub[(sub.pos_cal >= 15) & (sub.pos_cal <= 23)]
    folds_h2 = 0
    fold_biases = {}
    for fold, g in h2_part.groupby("fold"):
        cov_mean = g.groupby("pos_cal")["cobertura_classe1_media"].mean().mean()
        # melhor k em 15..23 tambem reportado
        fold_biases[fold] = round(float(cov_mean - 0.90), 4)
        if abs(cov_mean - 0.90) <= 0.05: folds_h2 += 1
    cov_low = float(sub[sub.pos_cal <= 3].cobertura_classe1_media.mean())
    cov_high = float(h2_part.cobertura_classe1_media.mean())
    h_rows.append({"metodo": met, "folds_IC_nominal_k1": by_k_folds[1], "folds_IC_nominal_k2": by_k_folds[2], "folds_IC_nominal_k3": by_k_folds[3],
        "H1_confirmada": bool(max(by_k_folds.values()) < 4), "folds_vies_le_5pp_pos15_23": folds_h2,
        "cob_media_k1_3": round(cov_low, 4), "cob_media_k15_23": round(cov_high, 4), "biases_k15_23": json.dumps(fold_biases)})
hdf = pd.DataFrame(h_rows)
hdf.to_csv("resumo_hipoteses_s1.csv", index=False)
print(hdf.to_string())
