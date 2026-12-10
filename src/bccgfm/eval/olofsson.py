"""Estimador de área e acurácia com amostragem estratificada (Olofsson et al., 2014, RSE 148:42-57;
Stehman, 2014). Suporta estratos de AMOSTRAGEM diferentes das classes do MAPA avaliado.

Entradas por unidade amostral: estrato h, referência y (0/1), mapa m (0/1).
Pesos: W_h = N_h / N (proporção de área do estrato); probabilidade de inclusão pi_h = n_h / N_h.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def stratified_area_estimate(df: pd.DataFrame, stratum_area: dict, pixel_area_ha: float = 0.01,
                             strata_col="stratum", ref_col="ref", map_col="map", z=1.96):
    """Estimativas de área queimada, acurácia global, do usuário e do produtor com EP.

    stratum_area: {estrato: área total do estrato em ha (=N_h * área da unidade)}.
    Usa o estimador de razão/estratificado geral (Stehman 2014), válido quando estratos != classes do mapa.
    """
    A = float(sum(stratum_area.values()))
    out = {}
    g = df.groupby(strata_col)
    rows = []
    for h, d in g:
        Ah = stratum_area[h]; n = len(d)
        y = d[ref_col].to_numpy(float); m = d[map_col].to_numpy(float)
        rows.append(dict(h=h, Ah=Ah, n=n,
                         ybar=y.mean(), sy2=y.var(ddof=1) if n > 1 else 0.0,           # área queimada (ref)
                         oa=(y == m).mean(), soa2=(y == m).var(ddof=1) if n > 1 else 0.0,  # acurácia global
                         ym=(y * m).mean(), mbar=m.mean(),
                         s_ym=np.cov(y * m, m, ddof=1)[0, 1] if n > 1 else 0.0,
                         s_ym_y=np.cov(y * m, y, ddof=1)[0, 1] if n > 1 else 0.0,
                         s2_ym=(y * m).var(ddof=1) if n > 1 else 0.0,
                         s2_m=m.var(ddof=1) if n > 1 else 0.0))
    t = pd.DataFrame(rows)
    W = t.Ah / A
    p_burn = (W * t.ybar).sum()
    v_p = (W**2 * t.sy2 / t.n).sum()
    out["area_queimada_ha"] = p_burn * A
    out["area_queimada_ic95_ha"] = z * np.sqrt(v_p) * A
    out["acuracia_global"] = (W * t.oa).sum()
    out["acuracia_global_ic95"] = z * np.sqrt((W**2 * t.soa2 / t.n).sum())
    # Acurácia do usuário (classe queimado): R = sum W ym / sum W m
    num, den_u, den_p = (W * t.ym).sum(), (W * t.mbar).sum(), (W * t.ybar).sum()
    ua = num / den_u if den_u else np.nan
    pa = num / den_p if den_p else np.nan
    vu = (W**2 * (t.s2_ym + ua**2 * t.s2_m - 2 * ua * t.s_ym) / t.n).sum() / den_u**2 if den_u else np.nan
    vp = (W**2 * (t.s2_ym + pa**2 * t.sy2 - 2 * pa * t.s_ym_y) / t.n).sum() / den_p**2 if den_p else np.nan
    out.update(acuracia_usuario=ua, acuracia_usuario_ic95=z * np.sqrt(vu), erro_comissao=1 - ua,
               acuracia_produtor=pa, acuracia_produtor_ic95=z * np.sqrt(vp), erro_omissao=1 - pa)
    out["area_mapeada_ha"] = den_u * A
    out["vies_area_mapa_ha"] = out["area_mapeada_ha"] - out["area_queimada_ha"]
    out["tabela_estratos"] = t
    return out
