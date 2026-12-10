"""Predição conformal split para segmentação binária, global e ESTRATIFICADA (Mondrian) por bioma/estrato.

Implementação própria (sem dependência obrigatória do MAPIE; ver ENVIRONMENT.md). Escore de não-conformidade
s = 1 - p(classe verdadeira). Conjunto predito: {c : 1 - p_c <= q_hat}. Cobertura alvo 1 - alpha.
H4: calibrar no bioma A e testar no B quebra a cobertura; calibrar por estrato (Mondrian) restaura.
"""
from __future__ import annotations

import numpy as np


def _qhat(scores, alpha):
    n = len(scores)
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return np.sort(scores)[k - 1] if n else 1.0


class StratifiedConformal:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha; self.q = {}; self.q_global = None

    def fit(self, p_burn, y, strata=None):
        p = np.asarray(p_burn, float).ravel(); y = np.asarray(y).astype(int).ravel()
        s = np.where(y == 1, 1 - p, p)
        self.q_global = _qhat(s, self.alpha)
        if strata is not None:
            st = np.asarray(strata).ravel()
            self.q = {k: _qhat(s[st == k], self.alpha) for k in np.unique(st)}
        return self

    def predict_sets(self, p_burn, strata=None):
        """Devolve matriz booleana (N, 2): [nao_queimado ∈ conjunto, queimado ∈ conjunto]."""
        p = np.asarray(p_burn, float).ravel()
        if strata is None or not self.q:
            q = np.full_like(p, self.q_global)
        else:
            st = np.asarray(strata).ravel(); q = np.array([self.q.get(k, self.q_global) for k in st])
        return np.stack([p <= q, (1 - p) <= q], axis=1)

    @staticmethod
    def coverage(sets, y, strata=None):
        y = np.asarray(y).astype(int).ravel(); hit = sets[np.arange(len(y)), y]
        out = {"global": float(hit.mean()), "tamanho_medio": float(sets.sum(1).mean())}
        if strata is not None:
            st = np.asarray(strata).ravel()
            out.update({f"estrato_{k}": float(hit[st == k].mean()) for k in np.unique(st)})
        return out
