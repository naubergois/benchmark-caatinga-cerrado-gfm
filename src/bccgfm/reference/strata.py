"""Definição dos estratos de amostragem a partir de evidências AUTOMÁTICAS (nunca verdade).

Estratos (cruzados com bioma e, no benchmark completo, com ano e UF):
  E1_consenso      : >=2 produtos de área (MapBiomas, MCD64A1, FireCCI) marcam queimado
  E2_um_produto    : exatamente 1 produto de área marca queimado
  E3_so_foco       : nenhum produto de área, mas foco FIRMS a <= 1 km no intervalo pré->pós
  E4_so_espectral  : nenhum produto nem foco, mas dNBR >= limiar (candidato a queimada "escondida")
  E5_sem_evidencia : nenhum sinal (estrato grande, taxa de amostragem baixa; essencial p/ omissão)
Produtos ausentes (ex.: MapBiomas bloqueado) entram como NaN e simplesmente não votam.
"""
from __future__ import annotations

import numpy as np

STRATA = ["E1_consenso", "E2_um_produto", "E3_so_foco", "E4_so_espectral", "E5_sem_evidencia"]
DNBR_THR = 0.10  # limiar baixo de propósito (Key & Benson: ~0.10 = baixa severidade); ajustar no piloto


def stratum_codes(product_votes: list[np.ndarray], firms_near: np.ndarray, dnbr: np.ndarray, thr: float = DNBR_THR):
    """Devolve array int (0..4) com o índice em STRATA. product_votes: lista de arrays 0/1/NaN."""
    votes = np.zeros(dnbr.shape, dtype="int16")
    for v in product_votes:
        v = np.asarray(v, float)
        votes += np.nan_to_num(v, nan=0).astype("int16")
    code = np.full(dnbr.shape, 4, dtype="int8")
    code[(votes == 0) & ~firms_near & (np.nan_to_num(dnbr, nan=-9) >= thr)] = 3
    code[(votes == 0) & firms_near] = 2
    code[votes == 1] = 1
    code[votes >= 2] = 0
    return code
