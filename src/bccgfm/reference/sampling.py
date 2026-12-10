"""Amostragem probabilística estratificada da referência OURO.

Unidade amostral: plot de 3x3 pixels S2 (30 m x 30 m) centrado num pixel de 10 m; população = todos os plots
não sobrepostos da área de estudo (grade de 30 m). Probabilidade de inclusão pi_h = n_h / N_h; peso = 1/pi_h.
Alocação: mínimo por estrato (n_min) para estratos raros + restante proporcional a sqrt(N_h) (compromisso entre
proporcional, bom para área, e igual, bom para acurácia do usuário; cf. Olofsson et al. 2014).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def allocate(N_h: dict, n_total: int, n_min: int = 50) -> dict:
    keys = [k for k, v in N_h.items() if v > 0]
    n = {k: min(N_h[k], n_min) for k in keys}
    rest = n_total - sum(n.values())
    if rest > 0:
        w = np.array([np.sqrt(N_h[k]) for k in keys]); w = w / w.sum()
        extra = np.floor(w * rest).astype(int)
        for k, e in zip(keys, extra):
            n[k] = int(min(N_h[k], n[k] + e))
        # distribui o resto do arredondamento pelos maiores estratos com folga
        for k in sorted(keys, key=lambda k: -N_h[k]):
            if sum(n.values()) >= n_total:
                break
            if n[k] < N_h[k]:
                n[k] += 1
    return n


def draw(frame: pd.DataFrame, n_total: int = 450, n_min: int = 50, strata_col: str = "stratum", seed: int = 20261210):
    """frame: uma linha por unidade da POPULAÇÃO (com coluna de estrato). Devolve amostra com pesos."""
    rng = np.random.default_rng(seed)
    N_h = frame[strata_col].value_counts().to_dict()
    n_h = allocate(N_h, n_total, n_min)
    parts = []
    for h, n in n_h.items():
        pool = frame.index[frame[strata_col] == h].to_numpy()
        pick = rng.choice(pool, size=n, replace=False)
        d = frame.loc[pick].copy()
        d["N_h"] = N_h[h]; d["n_h"] = n; d["pi"] = n / N_h[h]; d["weight"] = N_h[h] / n
        parts.append(d)
    s = pd.concat(parts)
    s = s.sample(frac=1, random_state=seed)  # ordem aleatória: o intérprete não vê o estrato pela ordem
    s["unit_id"] = [f"U{i:04d}" for i in range(1, len(s) + 1)]
    return s, N_h, n_h
