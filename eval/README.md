# Avaliação

Código em `src/bccgfm/eval/`: `metrics.py` (F1/IoU/omissão/comissão por classe de tamanho e IC bootstrap),
`olofsson.py` (área e acurácias com amostragem estratificada), `calibration.py` (ECE), `conformal.py`
(conformal split global e estratificado/Mondrian), `agreement.py` (acordo intra-intérprete).
`metrics.yaml` fixa as escolhas; `tabela_custo.csv` é preenchida a cada rodada.
