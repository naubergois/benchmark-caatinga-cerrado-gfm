#!/usr/bin/env python3
"""Concordância entre a revisão cega do ChatGPT (101 unidades) e a interpretação por IA.

Referências por IA — NÃO é ouro humano.

Entradas (somente leitura):
  data/reference/benchmark/revisao_chatgpt/revisao_chatgpt.csv
  data/reference/benchmark/pacote_interpretacao/interpretacao_ia.csv
  data/reference/benchmark/pacote_interpretacao/interpretacao_ia_visual.csv (se existir)
Saída: data/reference/benchmark/revisao_chatgpt/concordancia/

Não abre chave_NAO_ABRIR, interpretacao.csv, sample_master, estratos, prata, fila nem produtos.
Uso: .venv/bin/python scripts/concordancia_revisao_chatgpt.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "data/reference/benchmark/revisao_chatgpt/revisao_chatgpt.csv"
IA = ROOT / "data/reference/benchmark/pacote_interpretacao/interpretacao_ia.csv"
IAV = ROOT / "data/reference/benchmark/pacote_interpretacao/interpretacao_ia_visual.csv"
OUT = ROOT / "data/reference/benchmark/revisao_chatgpt/concordancia"
CLASSES3 = ["0", "1", "NI"]
SEED = 20261213
NBOOT = 2000


def norm(s):
    return s.fillna("").astype(str).str.strip().replace({"": "NA", "nan": "NA"})


def kappa(a, b, labels):
    if len(a) == 0:
        return np.nan
    k = cohen_kappa_score(a, b, labels=labels)
    return float(k)


def boot_ci(a, b, labels, rng):
    a = np.asarray(a); b = np.asarray(b); n = len(a)
    if n == 0:
        return (np.nan, np.nan)
    vals = []
    for _ in range(NBOOT):
        idx = rng.integers(0, n, n)
        try:
            v = cohen_kappa_score(a[idx], b[idx], labels=labels)
        except Exception:
            continue
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (np.nan, np.nan)
    return tuple(np.percentile(vals, [2.5, 97.5]))


def pair_metrics(df, ca, cb, name_a, name_b, conjunto, rng):
    a, b = df[ca], df[cb]
    both = (a.isin(["0", "1"])) & (b.isin(["0", "1"]))
    sub = df[both]
    po = float((sub[ca] == sub[cb]).mean()) if len(sub) else np.nan
    k = kappa(sub[ca], sub[cb], ["0", "1"])
    klo, khi = boot_ci(sub[ca], sub[cb], ["0", "1"], rng)
    # NI como terceira classe (inclui NA como ausente -> não ocorre aqui)
    po3 = float((a == b).mean())
    k3 = kappa(a, b, CLASSES3)
    k3lo, k3hi = boot_ci(a, b, CLASSES3, rng)
    a_ni_b_lab = int(((a == "NI") & b.isin(["0", "1"])).sum())
    b_ni_a_lab = int(((b == "NI") & a.isin(["0", "1"])).sum())
    burned_union = int(((a == "1") | (b == "1")).sum())
    burned_both = int(((a == "1") & (b == "1")).sum())
    return {
        "comparacao": f"{name_a} x {name_b}",
        "conjunto": conjunto,
        "n": len(df),
        "n_ambas_0ou1": int(both.sum()),
        "concordancia_pct_ambas_0ou1": round(100 * po, 1) if len(sub) else np.nan,
        "kappa_ambas_0ou1": round(k, 3) if np.isfinite(k) else np.nan,
        "kappa_ic95_baixo": round(klo, 3) if np.isfinite(klo) else np.nan,
        "kappa_ic95_alto": round(khi, 3) if np.isfinite(khi) else np.nan,
        "concordancia_pct_3classes_com_NI": round(100 * po3, 1),
        "kappa_3classes_com_NI": round(k3, 3) if np.isfinite(k3) else np.nan,
        "kappa3_ic95_baixo": round(k3lo, 3) if np.isfinite(k3lo) else np.nan,
        "kappa3_ic95_alto": round(k3hi, 3) if np.isfinite(k3hi) else np.nan,
        f"NI_so_em_{name_a}": a_ni_b_lab,
        f"NI_so_em_{name_b}": b_ni_a_lab,
        "NI_em_uma_so": a_ni_b_lab + b_ni_a_lab,
        "NI_nas_duas": int(((a == "NI") & (b == "NI")).sum()),
        "queimadas_uniao": burned_union,
        "queimadas_nas_duas": burned_both,
        "n_discordantes_3classes": int((a != b).sum()),
    }


def confusion(df, ca, cb, name_a, name_b):
    m = pd.crosstab(df[ca], df[cb]).reindex(index=CLASSES3, columns=CLASSES3, fill_value=0)
    m.index = [f"{name_a}={x}" for x in m.index]
    m.columns = [f"{name_b}={x}" for x in m.columns]
    m["total"] = m.sum(axis=1)
    m.loc["total"] = m.sum(axis=0)
    return m


def codes(s):
    s = "" if pd.isna(s) else str(s).strip()
    return [c.strip() for c in s.split(";") if c.strip()] or ["(nenhum)"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rev = pd.read_csv(REV, dtype=str)
    ia = pd.read_csv(IA, dtype=str)
    has_iav = IAV.exists()
    iav = pd.read_csv(IAV, dtype=str) if has_iav else None

    rev = rev[["id", "ref_queimado", "confianca_1a3", "fracao_queimada_plot", "caso_dificil", "obs"]].rename(
        columns=lambda c: c if c == "id" else f"{c}_chatgpt")
    iac = ia[["id", "ref_queimado", "confianca_1a3", "fracao_queimada_plot", "caso_dificil", "obs"]].rename(
        columns=lambda c: c if c == "id" else f"{c}_ia")
    for d in (rev, iac):
        for c in d.columns:
            if c.startswith("ref_"):
                d[c] = norm(d[c])
    d = rev.merge(iac, on="id", how="left", validate="1:1")
    assert len(d) == len(rev) == 101, (len(d), len(rev))
    assert d.ref_queimado_ia.notna().all()
    if has_iav:
        iv = iav[["id", "ref_queimado", "confianca_1a3", "caso_dificil", "obs"]].rename(
            columns=lambda c: c if c == "id" else f"{c}_ia_visual")
        iv["ref_queimado_ia_visual"] = norm(iv["ref_queimado_ia_visual"])
        d = d.merge(iv, on="id", how="left")

    # --- métricas
    rows = [pair_metrics(d, "ref_queimado_chatgpt", "ref_queimado_ia", "chatgpt", "ia", "101 revisadas", rng)]
    ia_all = ia[["id", "ref_queimado"]].copy(); ia_all["ref_queimado"] = norm(ia_all["ref_queimado"])
    if has_iav:
        rows.append(pair_metrics(d, "ref_queimado_chatgpt", "ref_queimado_ia_visual", "chatgpt", "ia_visual", "101 revisadas", rng))
        iv_all = iav[["id", "ref_queimado"]].copy(); iv_all["ref_queimado"] = norm(iv_all["ref_queimado"])
        both_ai = ia_all.merge(iv_all, on="id", suffixes=("_ia", "_ia_visual"))
        ids101 = set(d.id)
        rows.append(pair_metrics(both_ai[both_ai.id.isin(ids101)], "ref_queimado_ia", "ref_queimado_ia_visual", "ia", "ia_visual", "101 revisadas", rng))
        rows.append(pair_metrics(both_ai, "ref_queimado_ia", "ref_queimado_ia_visual", "ia", "ia_visual", "600 unidades", rng))
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "metricas_concordancia.csv", index=False)

    confusion(d, "ref_queimado_chatgpt", "ref_queimado_ia", "chatgpt", "ia").to_csv(OUT / "matriz_confusao_chatgpt_x_ia.csv")
    if has_iav:
        confusion(d, "ref_queimado_chatgpt", "ref_queimado_ia_visual", "chatgpt", "ia_visual").to_csv(OUT / "matriz_confusao_chatgpt_x_ia_visual.csv")

    # --- comparação completa das 101
    d["discordante"] = d.ref_queimado_chatgpt != d.ref_queimado_ia
    def tipo(r):
        a, b = r.ref_queimado_chatgpt, r.ref_queimado_ia
        if a == b:
            return "concordante"
        if "NI" in (a, b):
            return "NI_vs_rotulo"
        return "0_vs_1"
    d["tipo_discordancia"] = d.apply(tipo, axis=1)
    d.to_csv(OUT / "comparacao_101_unidades.csv", index=False)

    # --- unidades queimadas em qualquer fonte
    mask_b = (d.ref_queimado_chatgpt == "1") | (d.ref_queimado_ia == "1")
    if has_iav:
        mask_b |= d.ref_queimado_ia_visual == "1"
    cols_b = ["id", "ref_queimado_chatgpt", "confianca_1a3_chatgpt", "fracao_queimada_plot_chatgpt",
              "ref_queimado_ia", "confianca_1a3_ia", "fracao_queimada_plot_ia"]
    if has_iav:
        cols_b += ["ref_queimado_ia_visual", "confianca_1a3_ia_visual"]
    cols_b += ["caso_dificil_chatgpt", "caso_dificil_ia", "obs_chatgpt", "obs_ia"]
    burn = d[mask_b][cols_b].sort_values("id")
    burn["obs_chatgpt"] = burn.obs_chatgpt.fillna("").str.replace(r"^\[vista:[^\]]*\]\s*", "", regex=True)
    burn.to_csv(OUT / "unidades_queimadas_qualquer_fonte.csv", index=False)

    # --- discordâncias por caso difícil (códigos explodidos, de cada fonte)
    disc_rows = []
    for src in ["chatgpt", "ia"] + (["ia_visual"] if has_iav else []):
        col = f"caso_dificil_{src}"
        tmp = d[["id", col, "discordante", "tipo_discordancia"]].copy()
        tmp["codigo"] = tmp[col].apply(codes)
        tmp = tmp.explode("codigo")
        g = tmp.groupby("codigo").agg(n_unidades=("id", "nunique"),
                                      n_discordantes=("discordante", "sum")).reset_index()
        g2 = tmp[tmp.discordante].groupby(["codigo", "tipo_discordancia"]).size().unstack(fill_value=0).reset_index()
        g = g.merge(g2, on="codigo", how="left").fillna(0)
        g.insert(0, "codigos_de", src)
        g["pct_discordantes"] = (100 * g.n_discordantes / g.n_unidades).round(1)
        disc_rows.append(g)
    pd.concat(disc_rows).to_csv(OUT / "discordancias_por_caso_dificil.csv", index=False)

    # --- discordâncias por confiança
    conf_rows = []
    for src in ["chatgpt", "ia"] + (["ia_visual"] if has_iav else []):
        col = f"confianca_1a3_{src}"
        g = d.groupby(col).agg(n_unidades=("id", "count"), n_discordantes=("discordante", "sum")).reset_index()
        g2 = d[d.discordante].groupby([col, "tipo_discordancia"]).size().unstack(fill_value=0).reset_index()
        g = g.merge(g2, on=col, how="left").fillna(0).rename(columns={col: "confianca_1a3"})
        g.insert(0, "confianca_de", src)
        g["pct_discordantes"] = (100 * g.n_discordantes / g.n_unidades).round(1)
        conf_rows.append(g)
    d["par_confianca_chatgpt_ia"] = d.confianca_1a3_chatgpt.astype(str) + "/" + d.confianca_1a3_ia.astype(str)
    g = d.groupby("par_confianca_chatgpt_ia").agg(n_unidades=("id", "count"), n_discordantes=("discordante", "sum")).reset_index()
    g = g.rename(columns={"par_confianca_chatgpt_ia": "confianca_1a3"})
    g.insert(0, "confianca_de", "par chatgpt/ia")
    g["pct_discordantes"] = (100 * g.n_discordantes / g.n_unidades).round(1)
    conf_rows.append(g)
    pd.concat(conf_rows).to_csv(OUT / "discordancias_por_confianca.csv", index=False)

    # --- lista de adjudicação
    adj_cols = ["id", "ref_queimado_chatgpt", "confianca_1a3_chatgpt", "ref_queimado_ia", "confianca_1a3_ia"]
    if has_iav:
        adj_cols += ["ref_queimado_ia_visual", "confianca_1a3_ia_visual"]
    adj_cols += ["tipo_discordancia", "caso_dificil_chatgpt", "caso_dificil_ia", "obs_chatgpt", "obs_ia"]
    adj = d[d.discordante][adj_cols].sort_values(["tipo_discordancia", "id"]).copy()
    adj["obs_chatgpt"] = adj.obs_chatgpt.fillna("").str.replace(r"^\[vista:[^\]]*\]\s*", "", regex=True)
    adj["decisao_adjudicacao"] = ""
    adj.to_csv(OUT / "lista_adjudicacao.csv", index=False)

    print(met.to_string(index=False))
    print(confusion(d, "ref_queimado_chatgpt", "ref_queimado_ia", "chatgpt", "ia"))
    print("discordantes:", int(d.discordante.sum()), d.tipo_discordancia.value_counts().to_dict())
    print("ia_visual existe:", has_iav)
    print(burn[["id", "ref_queimado_chatgpt", "confianca_1a3_chatgpt", "ref_queimado_ia", "confianca_1a3_ia"]].to_string(index=False))


if __name__ == "__main__":
    main()
