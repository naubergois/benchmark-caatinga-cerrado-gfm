# Pré-registro local da nota metodológica conformal (2026-12-28 15:05:44 -03)

Registrado ANTES da execução de `rodar_nota_conformal.py` (pré-registro local no repositório, não em OSF).

## Escopo e rótulos
- Estudo controlado: os 24 arquivos em `eval/fase5_conformal/runs/*.json` (3 modelos: `aef_logreg`, `clay_lora`, `prithvi_lora`; splits S1 folds 0–4 e S4 fora_MA/fora_PI/fora_CE). Esses JSONs usam **prata de consenso (`prata_PROVISORIO`), NÃO ouro humano**. Probabilidades e rótulos pertencem ao mesmo arquivo salvo (nenhum vazamento). Teste fixo de cada run; reamostra-se SOMENTE a calibração, mantendo o número de negativos de calibração original constante e variando `pos_cal = 1..28` (restrito ao máximo de positivos disponíveis no fold; comparação entre todos os 5 folds de S1 usa o suporte comum k=1..23). 30 sementes fixas (20261228 + s, s=1..30).
- Âncora na referência interpretada por IA (`interpretacao_ia.csv`, **NÃO ouro humano**): calibração original de 173 unidades (1 positivo) e teste de 400 unidades (10 positivos), 6 modelos (`predicoes_ouro/*__ball.json`), reproduzindo `conformal_ouro_calib.csv` e medindo IC 95% por bootstrap de blocos de 50 km.

## Estimadores (nominais 0,90 e 0,95)
1. `split_lac`: LAC marginal com `_qhat` (`ceil((n+1)*(1-alpha))` -ésimo menor escore).
2. `mondrian_classe`: quantis separados por classe (yc=0 e yc=1).
3. `mondrian_estrato`: Mondrian por classe dentro de grupos de estrato de evidência (`T0/T1` baixa evidência, `T2`, `T3`, `T4`); fallback para o quantil LAC marginal do grupo quando o grupo tem <5 positivos na calibração reamostrada.
4. `cluster_bloco`: conformal agregado por bloco de 50 km (escore não-conformidade médio do bloco na calibração; quantil sobre blocos); conjunto aplicado por unidade.
5. `beta_binomial`: Mondrian por classe com nível quantílico da probabilidade posterior preditiva Beta-Binomial (prior Jeffreys Beta(0,5;0,5)) da massa de cauda: `u_c = 1 - (floor(alpha*n_c) + 0,5)/(n_c + 1)`, `q_c` = u_c-quantil empírico dos escores da classe (correção suavizadora quando n_c é pequeno).

## Hipóteses falsificáveis
- H1: para `pos_cal <= 3` (nominal 0,90), NENHUM dos 5 estimadores obtém IC 95% (bootstrap de blocos de 50 km no teste) contendo 0,90 em >=4/5 folds de S1.
- H2: para `pos_cal >= 15` (até o máximo comum de S1, 23), `mondrian_estrato` atinge cobertura média da classe queimada com viés absoluto |cov − 0,90| ≤ 0,05 em >=4/5 folds de S1, e sua cobertura média supera a de `pos_cal <= 3`. Se cair, reportar refutação e escrever o alerta metodológico.
- Regra de comunicação: nenhum número de cobertura condicional será relatado sem IC 95% (exceto ancoragem binomial crua explicitamente acompanhada de IC, nunca como claim de cobertura garantida).
