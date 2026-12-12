"""Avaliação baseada no desenho contra uma referência AMOSTRAL das 600 unidades ouro (PROTOCOLO §5, §10.1).

  --referencia ia    interpretação feita por assistente de IA (pacote_interpretacao/interpretacao_ia.csv).
                     NÃO é ouro: todas as saídas levam referencia=ia_NAO_OURO e vão para eval/referencia_ia/.
  --referencia ouro  interpretação cega humana do Nauber (pacote_interpretacao/interpretacao.csv). Recusa e sai se
                     ref_queimado estiver vazio ou se o arquivo vier marcado como IA. Saídas em eval/referencia_ouro/.

Estimadores (src/bccgfm/eval/design.py): pesos N_h/n'_h com NI como não resposta ajustada no estrato; totais TP/FP/FN/TN
ponderados (Stehman 2014); UA, PA, omissão, comissão, F1, IoU, OA; área queimada Σ N_h ȳ_h × área da unidade; IC 95% por
bootstrap estratificado (2000 réplicas, seed 20261218, as mesmas réplicas para todos os mapas) e IC analítico da área.
Domínios: geral, UF, ano, bioma, classe de tamanho do estrato de evidência (T0 sem evidência, T1 só foco, T2 < 25 ha,
T3 25-250 ha, T4 >= 250 ha), uso da terra.
Mapas avaliados:
  produtos (fase5_auditoria_produtos): MapBiomas Fogo c5.1, FireCCI51 (2019-2022), FireCCIS311 (2019-2024), MCD64A1 —
    mesmas regras jul-nov da pré-rotulagem; produto sem cobertura é avaliado só no domínio coberto;
  modelos (fase3 e fase4): predições de scripts/run_modelos_unidades_ouro.py (treino nas 900 unidades prata);
    fase3 = dnbr_fixo_027, dnbr_limiar_tr, aef_logreg, unet_scratch (todos os rótulos); fase4 = LoRA + baselines por orçamento.
  conformal (fase5_conformal, H4): calibração nas unidades ouro marcadas calib_conformal=1 (30% por estrato, sorteio da
    Fase 2), teste nas demais; split global (MAPIE LAC), Mondrian por bioma e Mondrian por classe (implementação própria);
    cobertura não ponderada e ponderada pelo desenho, por bioma e por classe.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from bccgfm.eval import design as D  # noqa: E402
from bccgfm.eval.conformal import _qhat  # noqa: E402
from bccgfm.paths import DATA, INTERIM  # noqa: E402

REF = DATA / "reference" / "benchmark"; PKG = REF / "pacote_interpretacao"
TAG = {"ia": "ia_NAO_OURO", "ouro": "ouro"}
DOM = [("geral", None), ("estado", "state"), ("ano", "year"), ("bioma", "biome"), ("classe_evidencia", "classe_evidencia"), ("uso_terra", "landuse")]
NIV = [0.90, 0.95]


def load_reference(kind, path):
    p = Path(path) if path else PKG / ("interpretacao_ia.csv" if kind == "ia" else "interpretacao.csv")
    if not p.exists():
        return None, f"arquivo ausente: {p}"
    L = pd.read_csv(p, dtype=str, keep_default_na=False)
    idc = "unit_id" if "unit_id" in L else "id"
    L = L.rename(columns={idc: "unit_id"}); L["ref_queimado"] = L.ref_queimado.str.strip().str.upper()
    if not L.ref_queimado.isin(["0", "1"]).any():
        return None, "ref_queimado vazio (interpretação não feita)"
    is_ia = L.get("interprete", pd.Series([""])).astype(str).str.contains("IA", case=True).any()
    if kind == "ouro" and is_ia:
        return None, "arquivo marcado como IA: não pode ser usado como ouro"
    if kind == "ia" and not is_ia:
        return None, "modo ia exige coluna interprete marcada como IA"
    return L, str(p)


def product_maps(G):
    from run_fase5_auditoria_produtos import attach_evidence
    d = attach_evidence(G[["unit_id"]].copy())
    yr = G.set_index("unit_id").year.reindex(d.unit_id).to_numpy()
    doy0 = pd.to_datetime(pd.Series(yr).astype(str) + "-07-01").dt.dayofyear.to_numpy()
    doy1 = pd.to_datetime(pd.Series(yr).astype(str) + "-11-30").dt.dayofyear.to_numpy()
    out = pd.DataFrame({"unit_id": d.unit_id})
    out["MapBiomas_Fogo_c5.1"] = d.mb_month.between(7, 11).astype(float).to_numpy()
    out["FireCCI51"] = np.where(d.firecci51_jd.notna(), (d.firecci51_jd > 0).astype(float), np.nan)
    out["FireCCIS311"] = np.where(d.fireccis311_jd.notna(), (d.fireccis311_jd > 0).astype(float), np.nan)
    out["MCD64A1"] = np.where(d.mcd_doy.notna(), ((d.mcd_doy >= doy0) & (d.mcd_doy <= doy1)).astype(float), np.nan)
    return out


def model_maps():
    P = {}
    for f in sorted((INTERIM / "predicoes_ouro").glob("*.json")):
        r = json.loads(f.read_text()); s = pd.Series(r["prob"], index=r["unit_ids"], dtype=float)
        if r["modelo"] == "dnbr":
            P[("dnbr_fixo_027", r["orcamento"])] = ((s >= 0.27).astype(float), None, r)
            P[("dnbr_limiar_tr", r["orcamento"])] = ((s >= r["limiar_treino"]).astype(float), None, r)
        else:
            P[(r["modelo"], r["orcamento"])] = ((s >= 0.5).astype(float), s, r)
    return P


def acc_table(v, R, maps, tag, unit_area, extra_cols=None):
    rows = []
    for name, col in maps:
        cov = v[col].notna().to_numpy()
        vv = v.assign(_m=v[col].fillna(0))
        for gname, gcol in DOM:
            keys = [("todos", np.ones(len(v), bool))] if gcol is None else [(str(k), (v[gcol] == k).to_numpy()) for k in sorted(v[gcol].unique())]
            for k, dm in keys:
                m = dm & cov
                if m.sum() == 0:
                    continue
                r = D.accuracy(vv, "_m", R, domain_mask=m)
                am = D.area(vv, R, unit_area, domain_mask=m, col="_m")
                rows.append(dict(referencia=tag, mapa=name, **(extra_cols or {}).get(name, {}), agrupamento=gname, grupo=k,
                                 n_sem_cobertura=int((dm & ~cov).sum()), **r, area_mapeada_ha=am["area_ha"]))
    return pd.DataFrame(rows)


def conformal(v, probs, R, tag):
    from mapie.classification import SplitConformalClassifier
    from aggregate_fase5_conformal import ProbRepasse
    cal = v.calib_conformal.eq(1).to_numpy(); te = ~cal; y = v.y_ref.to_numpy(); w = v.w.to_numpy(); bio = v.biome.to_numpy()
    rows = []
    for name, s in probs:
        p = s.reindex(v.unit_id).to_numpy(float); pc, yc = p[cal], y[cal]; pt, yt = p[te], y[te]
        mp = SplitConformalClassifier(estimator=ProbRepasse().fit(), confidence_level=NIV, conformity_score="lac", prefit=True)
        mp.conformalize(pc.reshape(-1, 1), yc); _, Sm = mp.predict_set(pt.reshape(-1, 1))
        sc = np.where(yc == 1, 1 - pc, pc)
        for i, lv in enumerate(NIV):
            sets = {"mapie_split_lac": Sm[:, :, i].astype(bool)}
            q0, q1 = _qhat(sc[yc == 0], 1 - lv), _qhat(sc[yc == 1], 1 - lv)
            sets["mondrian_classe"] = np.stack([pt <= q0, 1 - pt <= q1], 1)
            qb = {b: _qhat(sc[bio[cal] == b], 1 - lv) for b in np.unique(bio)}
            qv = np.array([qb[b] for b in bio[te]]); sets["mondrian_bioma"] = np.stack([pt <= qv, 1 - pt <= qv], 1)
            for met, S in sets.items():
                cov = S[np.arange(len(yt)), yt]; size = S.sum(1); wt = w[te]
                base = dict(referencia=tag, modelo=name, metodo=met, nivel_nominal=lv, n_cal=int(cal.sum()), pos_cal=int(yc.sum()),
                            n_teste=int(te.sum()), pos_teste=int(yt.sum()))
                for gname, mask in [("geral", np.ones(len(yt), bool))] + [(f"bioma={b}", bio[te] == b) for b in np.unique(bio)] + \
                                   [("classe=queimado", yt == 1), ("classe=nao_queimado", yt == 0)]:
                    if mask.sum() == 0: continue
                    rows.append(dict(**base, grupo=gname, n=int(mask.sum()), cobertura=cov[mask].mean(),
                                     cobertura_ponderada=np.average(cov[mask], weights=wt[mask]), tamanho_medio=size[mask].mean(),
                                     frac_incertos=(size[mask] == 2).mean(), frac_vazios=(size[mask] == 0).mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--referencia", choices=["ia", "ouro"], required=True)
    ap.add_argument("--rotulos", default=None); ap.add_argument("--out", default=None); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args(); t0 = time.time(); tag = TAG[a.referencia]
    out = Path(a.out) if a.out else ROOT / "eval" / ("referencia_ia" if a.referencia == "ia" else "referencia_ouro"); out.mkdir(parents=True, exist_ok=True)
    L, src = load_reference(a.referencia, a.rotulos)
    if L is None:
        msg = {"status": f"{a.referencia}_indisponivel", "motivo": src, "data": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "status.json").write_text(json.dumps(msg, indent=1, ensure_ascii=False)); print(msg); return
    G = pd.read_csv(REF / "sample_master.csv")
    M = pd.read_parquet(DATA / "benchmark" / "splits" / "manifest_unidades.parquet")[["unit_id", "calib_conformal", "block"]]
    G = G.merge(M, on="unit_id", how="left").merge(L[["unit_id", "ref_queimado"]], on="unit_id", how="left")
    G["y_ref"] = pd.to_numeric(G.ref_queimado, errors="coerce")
    G["classe_evidencia"] = G.stratum.str.split("|").str[-1]
    v, nr = D.prepare(G); unit_area = float(G.area_ha_unit.mean())
    R = D.replicates(v.stratum.to_numpy(), B=a.B)
    # ---- área
    ar = []
    for gname, gcol in DOM:
        keys = [("todos", None)] if gcol is None else [(str(k), (v[gcol] == k).to_numpy()) for k in sorted(v[gcol].unique())]
        for k, dm in keys:
            ar.append(dict(referencia=tag, agrupamento=gname, grupo=k, **D.area(v, R, unit_area, domain_mask=dm)))
    A = pd.DataFrame(ar); (out / "area").mkdir(exist_ok=True); A.to_csv(out / "area" / "area_queimada.csv", index=False, float_format="%.5g")
    nr.assign(referencia=tag).to_csv(out / "area" / "nao_resposta_por_estrato.csv", index=False)
    # ---- produtos
    PM = product_maps(G); vp = v.merge(PM, on="unit_id", how="left")
    prods = ["MapBiomas_Fogo_c5.1", "FireCCI51", "FireCCIS311", "MCD64A1"]
    TP = acc_table(vp, R, [(p, p) for p in prods], tag, unit_area)
    (out / "fase5_auditoria_produtos").mkdir(exist_ok=True); TP.to_csv(out / "fase5_auditoria_produtos" / "metricas_produtos.csv", index=False, float_format="%.4f")
    # ---- modelos
    MM = model_maps(); vm = v.copy(); maps = []; extra = {}; probs = []
    for (mo, b), (mp, s, r) in MM.items():
        col = f"{mo}__b{b}"; vm[col] = mp.reindex(vm.unit_id).to_numpy(); maps.append((col, col)); extra[col] = {"modelo": mo, "orcamento": b}
        if s is not None and b == "all": probs.append((mo, s))
    TM = acc_table(vm, R, maps, tag, unit_area, extra)
    f3 = ["dnbr_fixo_027", "dnbr_limiar_tr", "aef_logreg", "unet_scratch"]
    (out / "fase3").mkdir(exist_ok=True); (out / "fase4").mkdir(exist_ok=True)
    if len(TM):
        TM[TM.modelo.isin(f3) & (TM.orcamento == "all")].to_csv(out / "fase3" / "metricas_baselines.csv", index=False, float_format="%.4f")
        TM.to_csv(out / "fase4" / "metricas_modelos_por_orcamento.csv", index=False, float_format="%.4f")
    # ---- conformal
    (out / "fase5_conformal").mkdir(exist_ok=True)
    CF = conformal(v, probs, R, tag) if probs else pd.DataFrame()
    CF.to_csv(out / "fase5_conformal" / "conformal_ouro_calib.csv", index=False, float_format="%.4f")
    ger = lambda T: T[T.agrupamento == "geral"]
    resumo = {"referencia": tag, "rotulos": src, "aviso": ("Referencia interpretada por assistente de IA (NAO e ouro humano cego). Metricas servem como ensaio do "
              "pipeline e comparacao humano x IA; nao substituem o ouro.") if a.referencia == "ia" else "Ouro: interpretacao cega humana.",
              "n_unidades": int(len(G)), "n_validas": int(len(v)), "ni": int(G.ref_queimado.eq("NI").sum()), "queimadas_ref": int(v.y_ref.sum()),
              "replicas_bootstrap": a.B, "area_unidade_ha": unit_area,
              "area_total": json.loads(A[A.agrupamento == "geral"].to_json(orient="records"))[0],
              "produtos_geral": json.loads(ger(TP)[["mapa", "n", "n_sem_cobertura", "pos_ref", "f1", "f1_ic95_lo", "f1_ic95_hi", "ua", "ua_ic95_lo", "ua_ic95_hi", "pa", "pa_ic95_lo", "pa_ic95_hi"]].to_json(orient="records")),
              "modelos_geral_todos_rotulos": json.loads(ger(TM[TM.orcamento == "all"])[["modelo", "f1", "f1_ic95_lo", "f1_ic95_hi", "ua", "pa"]].to_json(orient="records")) if len(TM) else [],
              "tempo_s": round(time.time() - t0, 1)}
    (out / "resumo.json").write_text(json.dumps(resumo, indent=1, ensure_ascii=False, default=float))
    pd.set_option("display.width", 250)
    print(A[A.agrupamento == "geral"].round(3).to_string())
    cols = ["mapa", "n", "pos_ref", "pos_mapa", "f1", "f1_ic95_lo", "f1_ic95_hi", "ua", "ua_ic95_lo", "ua_ic95_hi", "pa", "pa_ic95_lo", "pa_ic95_hi", "iou", "area_mapeada_ha"]
    print(ger(TP)[cols].round(3).to_string())
    if len(TM): print(ger(TM[TM.orcamento == "all"])[cols].round(3).to_string())
    if len(CF): print(CF[CF.grupo == "geral"][["modelo", "metodo", "nivel_nominal", "n_teste", "pos_teste", "cobertura", "cobertura_ponderada", "tamanho_medio", "frac_incertos", "frac_vazios"]].round(3).to_string())


if __name__ == "__main__":
    main()
