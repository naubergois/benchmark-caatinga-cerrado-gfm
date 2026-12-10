"""Referência com UM intérprete (mudança de desenho de 10/12/2026).

- Ouro: amostra probabilística estratificada (300-600 unidades), interpretada às cegas com S2 pré/pós + FIRMS.
- Prata (silver): consenso entre pré-rótulos automáticos (dNBR, GFM zero-shot) e produtos (MapBiomas Fogo,
  MCD64A1, FireCCI, FIRMS), SOMENTE fora da amostra ouro e SOMENTE para treino.
- Fila de revisão ativa: o intérprete revisa só o incerto/divergente do conjunto prata + auditoria aleatória.
- Acordo INTRA-intérprete: reinterpretação cega de 15% da amostra ouro.
"""
