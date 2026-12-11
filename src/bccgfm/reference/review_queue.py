"""Fila de revisão ativa + subconjunto cego de 15% para acordo INTRA-intérprete.

Escore de prioridade por unidade (maior = revisar primeiro):
  incerteza  = 1 - |2*p_media - 1|            (p_media = média das probabilidades disponíveis)
  divergência = desvio-padrão dos votos binários (dNBR, GFM, MapBiomas, MCD64A1, FireCCI, FIRMS)
  prioridade = 0.5*incerteza + 0.5*divergência_normalizada
Unidades com consenso alto (todos concordam e incerteza < tau) viram PRATA, exceto uma auditoria aleatória
(10% do consenso, limitada a 25% do orçamento) que também vai para a fila — isso permite estimar a taxa de erro dos rótulos prata.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VOTE_COLS = ["v_dnbr", "v_gfm", "v_mapbiomas", "v_mcd64a1", "v_firecci", "v_fireccis311", "v_firms"]
PROB_COLS = ["p_dnbr", "p_gfm"]


def score(df: pd.DataFrame, tau: float = 0.3) -> pd.DataFrame:
    d = df.copy()
    probs = d[[c for c in PROB_COLS if c in d]].astype(float)
    pm = probs.mean(axis=1, skipna=True)
    d["incerteza"] = 1 - (2 * pm - 1).abs()
    votes = d[[c for c in VOTE_COLS if c in d]].astype(float)
    d["n_votos"] = votes.notna().sum(axis=1)
    d["frac_queimado_votos"] = votes.mean(axis=1, skipna=True)
    d["divergencia"] = votes.std(axis=1, ddof=0, skipna=True).fillna(0) / 0.5
    d["prioridade"] = 0.5 * d["incerteza"].fillna(1) + 0.5 * d["divergencia"]
    cons = (d["divergencia"] == 0) & (d["incerteza"] < tau) & (d["n_votos"] >= 2)
    d["consenso_alto"] = cons
    d["rotulo_prata"] = np.where(cons, (d["frac_queimado_votos"] > 0.5).astype(int), -1)
    return d


def build_queue(df: pd.DataFrame, audit_frac: float = 0.10, budget: int | None = None, seed: int = 20261210,
                audit_cap: float = 0.25):
    rng = np.random.default_rng(seed)
    d = score(df)
    cons_idx = d.index[d.consenso_alto].to_numpy()
    n_aud = int(round(audit_frac * len(cons_idx)))
    if budget is not None:  # auditoria limitada a 25% do orçamento de revisão
        n_aud = min(n_aud, int(round(audit_cap * budget)))
    audit = rng.choice(cons_idx, size=n_aud, replace=False) if len(cons_idx) else []
    d["motivo"] = np.where(d.consenso_alto, "prata", "incerto_ou_divergente")
    d.loc[audit, "motivo"] = "auditoria_prata"
    unc = d[d.motivo == "incerto_ou_divergente"].sort_values("prioridade", ascending=False)
    aud = d[d.motivo == "auditoria_prata"]
    if budget is not None:  # a auditoria é sempre incluída; o orçamento corta só a cauda dos incertos
        unc = unc.head(max(0, budget - len(aud)))
        d.loc[d.motivo.eq("incerto_ou_divergente") & ~d.index.isin(unc.index), "motivo"] = "fora_do_orcamento"
    q = pd.concat([unc, aud]).sort_values("prioridade", ascending=False)
    return d, q


def blind_reinterpretation(gold: pd.DataFrame, frac: float = 0.15, seed: int = 20261211, id_col="unit_id"):
    """Sorteia 15% da amostra ouro, embaralha e dá novos IDs (R-xxxx) para o intérprete não reconhecer.
    A tabela de correspondência fica em arquivo separado (não abrir antes de terminar a reinterpretação)."""
    s = gold.sample(frac=frac, random_state=seed).copy()
    s = s.sample(frac=1, random_state=seed + 1)
    s["reint_id"] = [f"R{i:04d}" for i in range(1, len(s) + 1)]
    key = s[["reint_id", id_col]].copy()
    return s, key
