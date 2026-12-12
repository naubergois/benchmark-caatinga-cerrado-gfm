"""Estimadores baseados no desenho (amostra estratificada da referência; PROTOCOLO §5 e §10.1).

- Pesos: w_i = N_h / n'_h, em que n'_h = unidades do estrato h com referência válida (0/1). NI = não resposta,
  com o peso redistribuído dentro do estrato (ajuste de não resposta por estrato).
- Totais estimados: T̂P = Σ w·1[m=1,y=1], F̂P, F̂N, T̂N (estimador de razão de Stehman 2014, estratos ≠ classes do mapa).
  UA = TP/(TP+FP) (acurácia do usuário, 1 − comissão); PA = TP/(TP+FN) (do produtor, 1 − omissão);
  F1 = 2TP/(2TP+FP+FN); IoU = TP/(TP+FP+FN); OA = (TP+TN)/N̂.
- Área queimada: Â = Σ_h N_h ȳ_h × área da unidade (ha); V̂ = Σ_h N_h² (1 − n'_h/N_h) s_h² / n'_h (analítico).
- IC 95%: bootstrap estratificado (reamostra unidades válidas dentro de cada estrato, n'_h com reposição),
  percentis 2,5–97,5; domínios (UF, ano, bioma, classe) são estimados dentro de cada réplica (estimação de domínio).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def prepare(df: pd.DataFrame, ref_col="y_ref", strata_col="stratum", N_col="N_h"):
    """Mantém só referência 0/1 e recalcula pesos N_h / n'_h. Devolve (df_validos, tabela_nao_resposta)."""
    d = df.copy()
    d["_valido"] = d[ref_col].isin([0, 1])
    nr = d.groupby(strata_col).agg(n_h=("_valido", "size"), n_valido=("_valido", "sum"), N_h=(N_col, "first")).reset_index()
    v = d[d._valido].copy()
    v[ref_col] = v[ref_col].astype(int)
    nv = v.groupby(strata_col)[ref_col].transform("size")
    v["w"] = v[N_col] / nv
    sem = nr[nr.n_valido == 0]
    if len(sem):  # estrato sem nenhuma resposta: não dá para ajustar dentro do estrato
        nr["aviso"] = np.where(nr.n_valido == 0, "estrato_sem_resposta_valida", "")
    return v.reset_index(drop=True), nr


def replicates(strata, B=2000, seed=20261218):
    """Matriz (B, n) de índices de bootstrap estratificado (mesma para todos os mapas => comparações pareadas)."""
    rng = np.random.default_rng(seed); strata = np.asarray(strata); n = len(strata)
    R = np.empty((B, n), dtype=np.int32)
    for h in np.unique(strata):
        ix = np.where(strata == h)[0]
        R[:, ix] = ix[rng.integers(0, len(ix), size=(B, len(ix)))]
    return R


def _metrics_from_totals(tp, fp, fn, tn):
    with np.errstate(invalid="ignore", divide="ignore"):
        ua = tp / (tp + fp); pa = tp / (tp + fn)
        return dict(f1=2 * tp / (2 * tp + fp + fn), iou=tp / (tp + fp + fn), ua=ua, pa=pa,
                    comissao=1 - ua, omissao=1 - pa, oa=(tp + tn) / (tp + fp + fn + tn))


def totals(y, m, w, mask=None):
    """Totais ponderados; aceita matrizes (B, n) para réplicas."""
    y = np.asarray(y, float); m = np.asarray(m, float); w = np.asarray(w, float)
    if mask is not None:
        w = w * mask
    return ((w * y * m).sum(-1), (w * (1 - y) * m).sum(-1), (w * y * (1 - m)).sum(-1), (w * (1 - y) * (1 - m)).sum(-1))


KEYS = ["f1", "iou", "ua", "pa", "omissao", "comissao", "oa"]


def accuracy(v, map_col, R, ref_col="y_ref", domain_mask=None):
    """Métricas ponderadas + IC 95% (bootstrap estratificado) para um mapa binário nas unidades válidas v."""
    y, m, w = v[ref_col].to_numpy(), v[map_col].to_numpy(), v["w"].to_numpy()
    dm = np.ones(len(v), bool) if domain_mask is None else np.asarray(domain_mask, bool)
    tp, fp, fn, tn = totals(y, m, w, dm)
    out = dict(n=int(dm.sum()), pos_ref=int((y[dm] == 1).sum()), pos_mapa=int((m[dm] == 1).sum()),
               tp_ponderado=tp, fp_ponderado=fp, fn_ponderado=fn, **_metrics_from_totals(tp, fp, fn, tn))
    bt = _metrics_from_totals(*totals(y[R], m[R], w[R], dm[R]))
    for k in KEYS:
        col = np.asarray(bt[k], float); col = col[np.isfinite(col)]
        out[f"{k}_ic95_lo"] = float(np.percentile(col, 2.5)) if len(col) >= 50 else np.nan
        out[f"{k}_ic95_hi"] = float(np.percentile(col, 97.5)) if len(col) >= 50 else np.nan
    return out


def area(v, R, unit_area_ha, ref_col="y_ref", strata_col="stratum", N_col="N_h", domain_mask=None, col=None):
    """Área queimada estimada (ha) e IC 95%: analítico (só no domínio total) e bootstrap estratificado."""
    col = col or ref_col
    y, w = v[col].to_numpy(float), v["w"].to_numpy()
    dm = np.ones(len(v), bool) if domain_mask is None else np.asarray(domain_mask, bool)
    est = float((w * y * dm).sum() * unit_area_ha)
    bt = (w[R] * y[R] * dm[R]).sum(1) * unit_area_ha
    out = dict(area_ha=est, area_ic95_lo_boot=float(np.percentile(bt, 2.5)), area_ic95_hi_boot=float(np.percentile(bt, 97.5)),
               area_dominio_ha=float((w * dm).sum() * unit_area_ha), n=int(dm.sum()), pos=int((y[dm] == 1).sum()))
    out["fracao_queimada"] = est / out["area_dominio_ha"] if out["area_dominio_ha"] else np.nan
    if domain_mask is None:
        g = v.groupby(strata_col)
        var = sum((d[N_col].iloc[0] ** 2) * (1 - len(d) / d[N_col].iloc[0]) * d[col].var(ddof=1) / len(d) for _, d in g if len(d) > 1)
        se = np.sqrt(var) * unit_area_ha
        out.update(area_ep_analitico_ha=float(se), area_ic95_lo_analitico=est - 1.96 * se, area_ic95_hi_analitico=est + 1.96 * se)
    return out
