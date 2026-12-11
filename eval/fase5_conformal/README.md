# Fase 5 — calibração conformal split (MAPIE) — PROVISÓRIO

> **PROVISÓRIO: referência = prata de alto consenso, NÃO é ouro.** A amostra ouro (600 unidades) aguarda a
> interpretação cega do Nauber. Toda cobertura abaixo foi medida contra rótulos prata (casos "fáceis", de consenso
> unânime); contra o ouro, espera-se cobertura menor. Coluna `referencia=prata_PROVISORIO` em todos os CSVs.

## O que foi feito
- Modelos: Clay v1 LoRA, Prithvi-EO-2.0-300M LoRA e AlphaEarth logreg (os melhores da Fase 4), orçamento "todos".
- Splits: S1 (5 folds de blocos espaciais) e S4 (UF fora: MA, PI, CE), mesmas 900 unidades e testes da Fase 4.
- Calibração: dentro de cada fold, **20% do treino** vira calibração (estratificado por rótulo, seed `20261215` + soma
  dos códigos de `split+fold`). O modelo é **re-treinado nos 80% restantes** com os mesmos hiperparâmetros da Fase 4
  (LoRA r=8, alpha=16, backbone congelado; `--emin 10 --emax 40 --min-steps 120 --bs 16 --threads 2`; seed de treino
  20261213). Os checkpoints da Fase 4 não foram guardados e ela usou 100% do treino; por isso o re-treino.
- Conformal: `mapie.classification.SplitConformalClassifier` (**MAPIE 1.6.0**), `prefit=True`, escore `lac`
  (1 − p da classe verdadeira), níveis nominais 90% e 95%. O estimador é um repasse das probabilidades já calculadas.
  Conferência: a implementação própria (`src/bccgfm/eval/conformal.py`) gera exatamente os mesmos conjuntos (0 divergências).
- Variante complementar (implementação própria): **Mondrian por classe** (um quantil para queimado, outro para não queimado).
- IC 95% da cobertura: bootstrap por bloco de 50 km (1000 réplicas, seed 20261217) nas unidades empilhadas dos folds.

## Resultado principal (MAPIE split LAC; unidades de teste empilhadas, n = 900 por split)

| modelo | split | nominal | cobertura (IC 95%) | cobertura queimado | tamanho médio | incertos {0,1} | vazios |
|---|---|---|---|---|---|---|---|
| Clay LoRA | S1 | 90% | 0,888 (0,865–0,909) | 0,834 | 0,896 | 0,000 | 0,104 |
| Clay LoRA | S1 | 95% | 0,950 (0,935–0,963) | 0,926 | 0,962 | 0,000 | 0,038 |
| Prithvi LoRA | S1 | 90% | 0,882 (0,859–0,907) | 0,869 | 0,890 | 0,000 | 0,110 |
| Prithvi LoRA | S1 | 95% | 0,957 (0,943–0,970) | 0,920 | 0,971 | 0,000 | 0,029 |
| AlphaEarth logreg | S1 | 90% | 0,906 (0,885–0,927) | 0,863 | 0,916 | 0,000 | 0,084 |
| AlphaEarth logreg | S1 | 95% | 0,959 (0,946–0,971) | 0,920 | 0,982 | 0,000 | 0,018 |
| Clay LoRA | S4 | 90% | 0,867 (0,841–0,889) | 0,891 | 0,874 | 0,000 | 0,126 |
| Clay LoRA | S4 | 95% | 0,950 (0,936–0,963) | 0,931 | 0,962 | 0,000 | 0,038 |
| Prithvi LoRA | S4 | 90% | 0,877 (0,852–0,900) | 0,886 | 0,889 | 0,000 | 0,111 |
| Prithvi LoRA | S4 | 95% | 0,960 (0,947–0,972) | 0,937 | 0,980 | 0,003 | 0,023 |
| AlphaEarth logreg | S4 | 90% | 0,819 (0,787–0,850) | 0,794 | 0,827 | 0,000 | 0,173 |
| AlphaEarth logreg | S4 | 95% | 0,894 (0,870–0,919) | 0,891 | 0,913 | 0,000 | 0,087 |

Leitura (provisória):
- **95%**: os dois GFMs atingem a nominal em S1 e S4 (0,950–0,960); o AlphaEarth atinge em S1 (0,959) e fica abaixo em S4 (0,894).
- **90%**: todos ficam um pouco abaixo da nominal (0,87–0,89 nos GFMs), mas o IC de Prithvi/Clay em S1 e de Prithvi em S4 encosta em 0,90.
  O AlphaEarth em S4 fica bem abaixo (0,819), coerente com a quebra de permutabilidade entre UFs (fora_MA: 0,709).
- Conjuntos **incertos {0,1} são quase inexistentes** e os **vazios** fazem o papel de "incerteza": como os classificadores
  erram menos que α no binário, o quantil LAC fica abaixo de 0,5 e o conjunto vazio aparece onde p ≈ 0,5. O tamanho médio < 1
  é o comportamento esperado do LAC binário com classificador forte (ver Sadinle et al., 2019).
- **Cobertura na classe queimado** fica abaixo da marginal a 90% (0,83–0,89). O Mondrian por classe a eleva para 0,91–0,95
  com pouco custo (tabela em `conformal_por_split.csv`, `metodo=mondrian_classe_proprio`).
- F1 pontual (p ≥ 0,5) com 80% do treino: S1 Clay 0,953, Prithvi 0,946, AlphaEarth 0,928; S4 Clay 0,891, Prithvi 0,844,
  AlphaEarth 0,697 (S4 Prithvi cai em relação à Fase 4 por fora_CE: 0,667 com 3 positivos).

## Ressalvas
- **S4 fora_CE tem só 3 positivos** no teste: cobertura de queimados nesse fold (0,33–0,67) é anedótica.
- A garantia conformal é marginal e supõe permutabilidade entre calibração e teste. Em S4 a calibração vem de outras UFs,
  então a garantia não vale formalmente; a falha do AlphaEarth em fora_MA ilustra isso.
- Uma seed; um sorteio de calibração. H4 completo (S3 inter-bioma, Mondrian por bioma × tamanho, calibração com os 30% do
  ouro marcados `calib_conformal=1`) fica para depois do ouro.

## Arquivos
- `conformal_por_split.csv` — agregado por modelo × split × método × nível (cobertura + IC, por classe, tamanho, incertos, vazios, unitários, médias por fold).
- `conformal_por_fold.csv` — o mesmo por fold (S1 fold0–4; S4 fora_MA/PI/CE), com `aviso_poucos_positivos`.
- `cobertura_conformal.png` — cobertura vs nominal, tamanho médio e cobertura de queimados.
- `resumo.json` — versão do MAPIE, configuração, tabela e avisos.
- `runs/<modelo>__<split>__<fold>.json` — probabilidades de calibração e teste por unidade (retomável).

## Reproduzir
```bash
scripts/fase5_chain.sh                       # re-treino 80/20 (um processo por modelo × split; retomável) ~21 min de treino no M4
.venv/bin/python scripts/aggregate_fase5_conformal.py
```
Custo de nuvem: 0 (só Mac mini M4).
