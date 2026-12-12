"""Fase 5 (2) — auditoria dos produtos operacionais MapBiomas Fogo, FireCCI51 e FireCCIS311 nas unidades da amostra.

Parametrizado para rodar contra a PRATA agora (PROVISÓRIO) e contra o OURO depois da interpretação do Nauber, sem retrabalho:

  --referencia prata      rótulos prata de alto consenso (data/reference/benchmark/prata.parquet). PROVISÓRIO.
                          CIRCULAR: o consenso alto exige que TODOS os votos disponíveis concordem, e MapBiomas Fogo,
                          FireCCI51 e FireCCIS311 são votos do consenso (src/bccgfm/reference/review_queue.py). Logo,
                          onde o produto tem cobertura, ele concorda com a prata por construção (F1 = 1). Serve só para
                          testar o pipeline e medir cobertura; NÃO mede acurácia.
  --referencia prata_loo  sensibilidade "deixa-o-produto-de-fora": no pool prata completo (24.000 unidades), a referência
                          de cada produto é o consenso alto refeito SEM o voto daquele produto (mesma regra: todos os demais
                          votos disponíveis concordam, >= 2 votos, incerteza < 0,3). Menos circular, mas ainda dependente
                          (os outros votos são dNBR, MCD64A1, FIRMS e os outros produtos). PROVISÓRIO.
  --referencia ia         interpretação por assistente de IA (NÃO é ouro): delega a scripts/avaliar_referencia_amostral.py
                          (estimadores do desenho; saídas em eval/referencia_ia/, referencia=ia_NAO_OURO).
  --referencia ouro       (delegado a scripts/avaliar_referencia_amostral.py; saídas em eval/referencia_ouro/) rótulos da interpretação cega do Nauber (--rotulos; padrão
                          data/reference/benchmark/pacote_interpretacao/interpretacao.csv, colunas unit_id e ref_queimado
                          1/0/NI). NI = não resposta (excluída). Métricas ponderadas pelos pesos amostrais (sample_master.csv,
                          coluna weight; --sem-pesos desliga). Se o arquivo não existir ou ref_queimado estiver vazio, o
                          script registra "ouro_indisponivel" e sai sem calcular nada.

Conjuntos (--conjunto, só para prata; prata_loo usa sempre o pool de 24.000): chips900 = as 900 unidades prata com chip usadas nas Fases 3-5 (padrão);
prata_total = todas as unidades prata de alto consenso.
Regras de voto dos produtos (iguais às da pré-rotulagem, scripts/prelabel_benchmark.py):
  MapBiomas Fogo Col. 5.1 mensal: mês de queima em jul-nov do ano;
  FireCCI51 (MODIS 250 m, 2019-2022): JD > 0 em jul-nov (sem cobertura fora disso);
  FireCCIS311 (Sentinel-3 SYN 300 m, 2019-2024): JD > 0 em jul-nov (sem cobertura em 2025).
Unidades sem cobertura do produto ficam fora das métricas daquele produto (contadas em n_sem_cobertura).
Métricas por grupo (geral, estado, ano, bioma, bioma×estado): F1, precisão, recall, omissão (1-recall),
comissão (1-precisão), TP/FP/FN/TN e IC 95% por bootstrap de blocos de 50 km (1000 réplicas, seed 20261216).
Saída: <out>/<referencia>[_<conjunto>]/metricas_produtos.csv + resumo.json (padrão out = eval/fase5_auditoria_produtos).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from bccgfm.eval.metrics import bootstrap_ci, f1_iou  # noqa: E402
from bccgfm.paths import DATA, INTERIM  # noqa: E402
from bccgfm.reference.review_queue import score  # noqa: E402

REF = DATA / "reference" / "benchmark"; SP = DATA / "benchmark" / "splits"; SEED = 20261216
PRODUTOS = {"MapBiomas_Fogo_c5.1": "v_mapbiomas", "FireCCI51": "v_firecci", "FireCCIS311": "v_fireccis311"}
REF_TAG = {"prata": "prata_PROVISORIO", "prata_loo": "prata_loo_PROVISORIO", "ouro": "ouro"}


def product_votes(d):
    d = d.copy()
    d["v_mapbiomas"] = d.mb_month.between(7, 11).astype(float)
    d["v_firecci"] = np.where(d.firecci51_jd.notna(), (d.firecci51_jd > 0).astype(float), np.nan)
    d["v_fireccis311"] = np.where(d.fireccis311_jd.notna(), (d.fireccis311_jd > 0).astype(float), np.nan)
    return d


def attach_evidence(u):
    at = pd.read_parquet(INTERIM / "units" / "attrs_all.parquet").drop(columns=["year"])
    le = pd.read_parquet(INTERIM / "units" / "local_evidence.parquet").drop(columns=["lon", "lat", "year"])
    keep = [c for c in u.columns if c not in set(at.columns) | set(le.columns) or c == "unit_id"]
    return u[keep].merge(at, on="unit_id", how="left").merge(le, on="unit_id", how="left")


def metr(yt, yp, blocks, w=None, boot=1000):
    m = f1_iou(yt, yp, w); tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]
    r = dict(f1=m["f1"], precisao=tp / (tp + fp) if tp + fp else np.nan, recall=tp / (tp + fn) if tp + fn else np.nan,
             omissao=m["omission"], comissao=m["commission"], tp=tp, fp=fp, fn=fn, tn=tn)
    if boot and len(yt) >= 10 and len(np.unique(blocks)) >= 3:
        ci = bootstrap_ci(yt, yp, groups=blocks, n=boot, seed=SEED, w=w)
        r.update(f1_ic95_lo=ci["f1"][0], f1_ic95_hi=ci["f1"][1], omissao_ic95_lo=ci["omission"][0], omissao_ic95_hi=ci["omission"][1],
                 comissao_ic95_lo=ci["commission"][0], comissao_ic95_hi=ci["commission"][1])
    return r


def audit(d, ycol, tag, extra, boot, weighted=False):
    rows = []
    groups = [("geral", None), ("estado", "state"), ("ano", "year"), ("bioma", "biome"), ("bioma_estado", ["biome", "state"])]
    for prod, vc in PRODUTOS.items():
        dd = d if "ref_" + vc not in d else d.assign(**{ycol: d["ref_" + vc]})
        dd = dd[dd[ycol].isin([0, 1])]
        for gname, gcol in groups:
            it = [("todos", dd)] if gcol is None else dd.groupby(gcol)
            for key, g in it:
                key = "|".join(map(str, key)) if isinstance(key, tuple) else str(key)
                cov = g[vc].notna(); h = g[cov]
                rec = dict(referencia=tag, produto=prod, agrupamento=gname, grupo=key, n_unidades=int(len(g)),
                           n_com_cobertura=int(cov.sum()), n_sem_cobertura=int((~cov).sum()), pos_referencia=int(h[ycol].sum()), **extra)
                if len(h):
                    w = h["weight"].to_numpy(float) if weighted else None
                    rec.update(metr(h[ycol].astype(int).to_numpy(), h[vc].astype(int).to_numpy(), h["block"].to_numpy(), w, boot))
                rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--referencia", choices=["prata", "prata_loo", "ouro", "ia"], default="prata")
    ap.add_argument("--rotulos", default=None, help="CSV/parquet com unit_id e ref_queimado (ouro) ou rotulo_prata (prata)")
    ap.add_argument("--conjunto", choices=["chips900", "prata_total", "pool_24000"], default="chips900")
    ap.add_argument("--sem-pesos", action="store_true"); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "eval" / "fase5_auditoria_produtos"))
    a = ap.parse_args(); t0 = time.time()
    if a.referencia in ("ouro", "ia"):
        # Referências amostrais (ouro humano ou IA): estimadores do desenho (pesos N_h/n'_h, NI = não resposta,
        # bootstrap estratificado) em scripts/avaliar_referencia_amostral.py, que também avalia MCD64A1, modelos,
        # área e conformal. Saídas em eval/referencia_<ouro|ia>/.
        import subprocess
        cmd = [sys.executable, str(ROOT / "scripts" / "avaliar_referencia_amostral.py"), "--referencia", a.referencia]
        if a.rotulos: cmd += ["--rotulos", a.rotulos]
        sys.exit(subprocess.call(cmd))
    M = pd.read_parquet(SP / "manifest_unidades.parquet")[["unit_id", "block"]]
    if a.referencia == "prata_loo":
        a.conjunto = "pool_24000"  # a sensibilidade só faz sentido no pool inteiro (nas 900 o consenso já é unânime)
    tag = REF_TAG[a.referencia]; sub = a.referencia if a.referencia == "ouro" else f"{a.referencia}_{a.conjunto}"
    out = Path(a.out) / sub; out.mkdir(parents=True, exist_ok=True)
    weighted = False; extra = {}
    if a.referencia == "ouro":
        lab = Path(a.rotulos) if a.rotulos else REF / "pacote_interpretacao" / "interpretacao.csv"
        L = None
        if lab.exists():
            L = pd.read_csv(lab, dtype={"ref_queimado": str}) if lab.suffix == ".csv" else pd.read_parquet(lab)
            L["ref_queimado"] = L["ref_queimado"].astype(str).str.strip()
            if "unit_id" not in L or not L.ref_queimado.isin(["0", "1"]).any():
                L = None
        if L is None:
            msg = {"status": "ouro_indisponivel", "rotulos": str(lab), "data": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "mensagem": "Rotulos ouro ausentes ou vazios (aguarda a interpretacao cega do Nauber). Nada foi calculado."}
            (out / "resumo.json").write_text(json.dumps(msg, indent=1, ensure_ascii=False)); print(json.dumps(msg, ensure_ascii=False)); return
        G = pd.read_csv(REF / "sample_master.csv")
        nfill = int(L.ref_queimado.isin(["0", "1", "NI"]).sum())
        L = L[L.ref_queimado.isin(["0", "1"])][["unit_id", "ref_queimado"]].assign(y_ref=lambda x: x.ref_queimado.astype(int))
        d = attach_evidence(G.merge(L, on="unit_id", how="inner")).merge(M, on="unit_id", how="left")
        weighted = not a.sem_pesos; ycol = "y_ref"
        extra = dict(ponderado=weighted)
        info = {"rotulos": str(lab), "unidades_interpretadas": nfill, "unidades_validas_0_1": int(len(d)),
                "aviso": "Ouro = interpretacao cega do Nauber; NI excluido como nao resposta; metricas ponderadas pelo peso amostral" if weighted else "Ouro sem pesos"}
    else:
        P = pd.read_parquet(REF / "prerotulos_prata.parquet")
        if a.referencia == "prata":
            S = pd.read_parquet(a.rotulos) if a.rotulos else pd.read_parquet(REF / "prata.parquet")
            ids = S.unit_id if a.conjunto == "prata_total" else pd.read_csv(REF / "prata_chips_selecionados.csv").unit_id
            S = S[S.unit_id.isin(ids)][["unit_id", "rotulo_prata"]]
            d = product_votes(attach_evidence(P[P.unit_id.isin(S.unit_id)].drop(columns=["rotulo_prata"], errors="ignore"))).merge(S, on="unit_id").merge(M, on="unit_id", how="left")
            ycol = "rotulo_prata"
            info = {"aviso": "PROVISORIO: prata de alto consenso, NAO e ouro. CIRCULAR: MapBiomas Fogo, FireCCI51 e FireCCIS311 sao votos do consenso; "
                             "onde ha cobertura, concordam com a prata por construcao (F1=1). Mede cobertura, nao acuracia."}
        else:  # prata_loo: consenso refeito sem o voto do produto, no pool completo
            d = product_votes(attach_evidence(P)).merge(M, on="unit_id", how="left"); ycol = "y_ref"
            for vc in PRODUTOS.values():
                s = score(d.drop(columns=[vc]).assign(**{vc: np.nan}))
                d["ref_" + vc] = s["rotulo_prata"].to_numpy()
            d[ycol] = -1
            info = {"aviso": "PROVISORIO: consenso alto refeito SEM o voto do produto avaliado (deixa-o-produto-de-fora). Menos circular, "
                             "mas ainda dependente dos outros votos (dNBR, MCD64A1, FIRMS, demais produtos). NAO e ouro.",
                    "unidades_pool": int(len(d)), "unidades_referencia_por_produto": {p: int(d["ref_" + v].isin([0, 1]).sum()) for p, v in PRODUTOS.items()}}
    R = audit(d, ycol, tag, extra, a.boot, weighted)
    R.insert(1, "conjunto", "ouro_600" if a.referencia == "ouro" else a.conjunto)
    R.to_csv(out / "metricas_produtos.csv", index=False, float_format="%.4f")
    geral = R[R.agrupamento == "geral"].set_index("produto")[["n_com_cobertura", "n_sem_cobertura", "pos_referencia", "f1", "precisao", "recall", "omissao", "comissao"]]
    summ = {"referencia": tag, "conjunto": a.conjunto if a.referencia != "ouro" else "ouro_600", "seed_bootstrap": SEED, "replicas_bootstrap": a.boot,
            **info, "geral": json.loads(geral.to_json(orient="index")), "tempo_s": round(time.time() - t0, 1)}
    (out / "resumo.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=float))
    print(sub); print(geral.round(3).to_string())


if __name__ == "__main__":
    main()
