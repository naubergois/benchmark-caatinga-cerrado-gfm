#!/usr/bin/env python3
"""Nota conformal: escassez de positivos na calibracao (card #558 / Hermes #142).
Single-thread numpy, sem GPU. Le runs salvos; nao altera nenhum arquivo existente."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import glob, json, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/naubergois/Projetos/benchmark-caatinga-cerrado-gfm")
OUT = ROOT / "eval/fase5_conformal/nota_escassez_positivos_kimi"
sys_path_added = False
import sys
sys.path.insert(0, str(ROOT / "src"))
from bccgfm.eval.conformal import _qhat  # noqa: E402

NIVS = [0.90, 0.95]
SEEDS = [20261228 + s for s in range(30)]
METODOS = ["split_lac", "mondrian_classe", "mondrian_estrato", "cluster_bloco", "beta_binomial"]


def est_grupo(ev):
    # ev: 'T0'..'T4' ou label completo iniciado em T2 etc.
    t = str(ev)[:2]
    if t in ("T0", "T1"):
        return "T0_T1"
    return t if t in ("T2", "T3", "T4") else "outro"


def predict_sets(metodo, pc, yc, gc, bc, pt, gt, nivel):
    """Devolve (c0_bool, c1_bool) inclusao nas classes 0 e 1. Sem zeros de divisao."""
    alpha = 1.0 - nivel
    sc = np.where(yc == 1, 1.0 - pc, pc)
    q_marg = _qhat(sc, alpha)
    if metodo == "split_lac":
        return pt <= q_marg, (1.0 - pt) <= q_marg
    if metodo == "mondrian_classe":
        q0 = _qhat(sc[yc == 0], alpha) if (yc == 0).any() else q_marg
        q1 = _qhat(sc[yc == 1], alpha) if (yc == 1).any() else q_marg
        return pt <= q0, (1.0 - pt) <= q1
    if metodo == "mondrian_estrato":
        gset = sorted(set(est_grupo(g) for g in gc))
        c0 = np.zeros(len(pt), bool)
        c1 = np.zeros(len(pt), bool)
        for g in gset:
            m_cal = np.array([est_grupo(x) == g for x in gc])
            m_te = np.array([est_grupo(x) == g for x in gt])
            if not m_te.any():
                continue
            # Fallback pré-declarado para LAC marginal quando grupo calib tem <5 positivos
            if (yc[m_cal] == 1).sum() < 5:
                c0[m_te] = pt[m_te] <= q_marg
                c1[m_te] = (1.0 - pt[m_te]) <= q_marg
            else:
                qg0 = _qhat(sc[m_cal & (yc == 0)], alpha) if (m_cal & (yc == 0)).any() else q_marg
                qg1 = _qhat(sc[m_cal & (yc == 1)], alpha)
                c0[m_te] = pt[m_te] <= qg0
                c1[m_te] = (1.0 - pt[m_te]) <= qg1
        return c0, c1
    if metodo == "cluster_bloco":
        blocks = {}
        for s_i, b in zip(sc, bc):
            blocks.setdefault(b, []).append(s_i)
        sb = np.array([np.mean(v) for v in blocks.values()]) if blocks else np.array([1.0])
        q = _qhat(sb, alpha)
        return pt <= q, (1.0 - pt) <= q
    if metodo == "beta_binomial":
        qs = []
        for cls in (0, 1):
            sub = sc[yc == cls]
            n_c = len(sub)
            if n_c == 0:
                qs.append(q_marg)
            else:
                u_c = 1.0 - (np.floor(alpha * n_c) + 0.5) / (n_c + 1.0)
                k = min(n_c, max(1, int(np.ceil((n_c + 1) * u_c))))
                qs.append(np.sort(sub)[k - 1])
        return pt <= qs[0], (1.0 - pt) <= qs[1]
    raise ValueError(metodo)


def metrics_sets(c0, c1, yt):
    size = c0.astype(int) + c1.astype(int)
    hit = np.where(yt == 1, c1, c0)
    y0 = yt == 0
    y1 = yt == 1
    return {
        "cov_geral": float(hit.mean()),
        "cov_classe1": float(hit[y1].mean()) if y1.any() else np.nan,
        "cov_classe0": float(hit[y0].mean()) if y0.any() else np.nan,
        "size_medio": float(size.mean()),
        "frac_vazios": float((size == 0).mean()),
    }


def bloco_boot_ci(per_unit_cov_seeds, yt, blocks, n_boot=200, seed=20261217):
    """IC 95% da media de cobertura da classe 1 (e geral) agregada nas seeds, resamplando blocos."""
    # per_unit_cov_seeds: array (n_seeds, n_test) de hits 0/1
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    bidx = {b: np.where(blocks == b)[0] for b in ub}
    mean_per_unit = per_unit_cov_seeds.mean(axis=0)
    vals = []
    for _ in range(n_boot):
        chosen = rng.choice(ub, size=len(ub), replace=True)
        idx = np.concatenate([bidx[b] for b in chosen])
        vals.append(mean_per_unit[idx].mean())
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main():
    t0 = time.time()
    M = pd.read_parquet(ROOT / "data/benchmark/splits/manifest_unidades.parquet")
    meta = {}
    for r in M.itertuples():
        meta[r.unit_id] = (str(getattr(r, "size_class")), str(getattr(r, "block")))

    rows = []
    files = sorted(glob.glob(str(ROOT / "eval/fase5_conformal/runs/*.json")))
    print(f"24-run files encontrados: {len(files)}", flush=True)
    for f in files:
        d = json.loads(Path(f).read_text())
        modelo, split, fold = d["modelo"], d["split"], str(d["fold"])
        pc_all = np.array(d["prob_cal"], float)
        yc_all = np.array(d["y_cal"], int)
        pt = np.array(d["prob_teste"], float)
        yt = np.array(d["y_teste"], int)
        gt_ev = [est_grupo(meta.get(u, ("?", "?"))[0]) for u in d["unit_ids_teste"]]
        bc_all = np.array([meta.get(u, ("?", str(i)))[1] for u, i in zip(d["unit_ids_cal"], range(len(pc_all)))])
        bt = np.array(d["bloco_teste"])
        pos_idx = np.where(yc_all == 1)[0]
        neg_idx = np.where(yc_all == 0)[0]
        n_neg_orig = len(neg_idx)
        max_k = min(28, len(pos_idx))
        for nivel in NIVS:
            for k in range(1, max_k + 1):
                for met in METODOS:
                    hits1_mat, g_list, s_list, c0_list = [], [], [], []
                    for seed in SEEDS:
                        rng = np.random.default_rng(seed + 1000 * k + (0 if nivel == 0.90 else 50000))
                        p_sel = rng.choice(pos_idx, size=k, replace=False)
                        n_sel = rng.choice(neg_idx, size=n_neg_orig, replace=False)
                        sel = np.concatenate([p_sel, n_sel])
                        pc, yc = pc_all[sel], yc_all[sel]
                        gc = [est_grupo(meta.get(d["unit_ids_cal"][i], ("?",))[0]) for i in sel]
                        bc = bc_all[sel]
                        c0, c1 = predict_sets(met, pc, yc, gc, bc, pt, gt_ev, nivel)
                        m = metrics_sets(c0, c1, yt)
                        hits1_mat.append(np.where(yt == 1, c1, c0)[yt == 1])
                        g_list.append(m["cov_geral"]); s_list.append(m["size_medio"]); c0_list.append(m["cov_classe0"])
                    m1 = np.array(hits1_mat)
                    lo1, hi1 = bloco_boot_ci(m1, yt[yt == 1], bt[yt == 1]) if m1.shape[1] > 0 else (np.nan, np.nan)
                    rows.append({
                        "parte": "controlado_prata", "modelo": modelo, "split": split, "fold": fold,
                        "pos_cal": k, "n_cal_total": k + n_neg_orig, "n_teste": len(yt), "pos_teste": int(yt.sum()),
                        "nivel_nominal": nivel, "metodo": met,
                        "cobertura_geral_media": round(float(np.mean(g_list)), 4),
                        "cobertura_classe0_media": round(float(np.mean(c0_list)), 4),
                        "tamanho_medio_conjunto": round(float(np.mean(s_list)), 4),
                        "cobertura_classe1_media": round(float(m1.mean()), 4),
                        "cobertura_classe1_ic_lo": round(lo1, 4),
                        "cobertura_classe1_ic_hi": round(hi1, 4),
                        "ic_contem_nominal": int((lo1 <= nivel <= hi1)) if not np.isnan(lo1) else 0,
                        "variancia_seeds_cob_classe1": round(float(m1.mean(axis=1).var(ddof=1)), 6),
                        "rotulo_referencia": "prata_PROVISORIO (nao e ouro humano)",
                    })
        print(f"Concluido {modelo} {split} {fold} (max_k={max_k}) t={time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tabela_cobertura_por_pos_cal.csv", index=False, float_format="%.5f")
    print("CSV principal salvo:", len(df), "linhas", flush=True)

    # ---- PARTE 2: ancora na referencia interpretada por IA (NAO ouro humano) ----
    REF = ROOT / "data/reference/benchmark"
    G = pd.read_csv(REF / "sample_master.csv")[["unit_id", "stratum"]]
    Mi = pd.read_parquet(ROOT / "data/benchmark/splits/manifest_unidades.parquet")[["unit_id", "calib_conformal", "block", "size_class"]]
    L = pd.read_csv(ROOT / "eval/referencia_ia_final/referencia_ia_final_600.csv", dtype=str, keep_default_na=False)
    idc = "id" if "id" in L else "unit_id"
    L = L.rename(columns={idc: "unit_id"})
    V = G.merge(Mi, on="unit_id", how="left").merge(L[["unit_id", "ref_queimado"]], on="unit_id", how="left")
    V["y_ref"] = pd.to_numeric(V["ref_queimado"].str.strip().str.upper(), errors="coerce")
    V = V.dropna(subset=["y_ref"]).copy()
    V["y_ref"] = V["y_ref"].astype(int)
    cal = V["calib_conformal"].eq(1).to_numpy()
    te = ~cal
    print(f"Ancora IA: n_cal={cal.sum()} pos_cal={V.loc[cal,'y_ref'].sum()} n_teste={te.sum()} pos_teste={V.loc[te,'y_ref'].sum()}", flush=True)

    arows = []
    import pandas as _pd
    pub = _pd.read_csv(ROOT / "eval/referencia_ia_final/fase5_conformal/conformal_ouro_calib.csv")
    for pfile in sorted((ROOT / "data/interim/predicoes_ouro").glob("*__ball.json")):
        r = json.loads(pfile.read_text())
        modelo = r["modelo"]
        if modelo == "dnbr":
            continue
        pmap = dict(zip(r["unit_ids"], r["prob"]))
        p_all = np.array([pmap.get(u, np.nan) for u in V["unit_id"]], float)
        ok = ~np.isnan(p_all)
        cmask = cal & ok; tmask = te & ok
        pc, yc = p_all[cmask], V.loc[cmask, "y_ref"].to_numpy()
        pt, yt = p_all[tmask], V.loc[tmask, "y_ref"].to_numpy()
        gc = list(V.loc[cmask, "size_class"]); gt = list(V.loc[tmask, "size_class"])
        bc = V.loc[cmask, "block"].astype(str).to_numpy(); bt = V.loc[tmask, "block"].astype(str).to_numpy()
        for nivel in NIVS:
            for met in METODOS:
                c0, c1 = predict_sets(met, pc, yc, gc, bc, pt, gt, nivel)
                m = metrics_sets(c0, c1, yt)
                c1bool = np.where(yt == 1, c1, c0)
                # binomial wilson interval (10 positivos -> IC largo) E block bootstrap
                from scipy.stats import binomtest
                k1 = int(c1bool[yt == 1].sum()); n1 = int((yt == 1).sum())
                ci = binomtest(k1, n1).proportion_ci(confidence_level=0.95)
                lo_bb, hi_bb = bloco_boot_ci(c1bool[yt == 1].reshape(1, -1), yt[yt == 1], bt[yt == 1]) if n1 else (np.nan, np.nan)
                arows.append({
                    "modelo": modelo, "metodo": met, "nivel_nominal": nivel, "pos_cal": int(yc.sum()), "n_cal": int(len(yc)),
                    "n_teste": int(len(yt)), "pos_teste": int((yt == 1).sum()), "cobertura_geral": round(m["cov_geral"], 4),
                    "cobertura_classe1": round(m["cov_classe1"], 4) if n1 else np.nan,
                    "ic95_wilson_lo": round(ci.low, 4) if n1 else np.nan, "ic95_wilson_hi": round(ci.high, 4) if n1 else np.nan,
                    "ic95_bloco50km_lo": round(lo_bb, 4), "ic95_bloco50km_hi": round(hi_bb, 4),
                    "tamanho_medio": round(m["size_medio"], 4), "frac_vazios": round(m["frac_vazios"], 4),
                    "rotulo_referencia": "referencia IA, NAO e ouro humano",
                })
    adf = pd.DataFrame(arows)
    adf.to_csv(OUT / "ancora_referencia_ia.csv", index=False)
    # Verificacao de replicacao contra CSV publicado
    diffs = []
    for r in adf.itertuples():
        if r.metodo in ("split_lac", "mondrian_classe") and abs(r.nivel_nominal - 0.90) < 1e-6:
            q = pub[(pub.modelo == r.modelo) & (pub.metodo == ("mapie_split_lac" if r.metodo == "split_lac" else "mondrian_classe")) & (pub.nivel_nominal.round(2) == 0.90) & (pub.grupo == "geral")]
            if len(q):
                diffs.append(abs(float(q.iloc[0].cobertura) - r.cobertura_geral))
    print("Max diferenca vs conformal_ouro_calib.csv (split_lac/mondrian general 0.90):", max(diffs) if diffs else None, flush=True)
    (OUT / "resumo_execucao.json").write_text(json.dumps({"n_controlado": len(df), "n_ancora": len(adf), "max_diff_replicacao_pub": max(diffs) if diffs else None, "tempo_s": round(time.time() - t0, 1)}, indent=2))
    print("PRONTO", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
