# manuscrito_rascunho/

Pasta de RASCUNHO do manuscrito: só estrutura, notas em tópicos e o mapa figura/tabela → arquivo de resultado.
Não há texto final.

**Avaliação principal (decisão do Nauber, 12/12/2026): referência amostral interpretada por IA (não é ouro humano)**,
resultados em [`eval/referencia_ia/`](../eval/referencia_ia/README.md). No texto, figuras e tabelas, usar sempre esse
nome; nunca chamar de ouro humano. Os resultados contra a prata de alto consenso são **secundários/provisórios**
(suplemento).

- `ESQUELETO.md` — seções do artigo com notas em tópicos, incluindo o protocolo da interpretação por IA (§3.1).
- `FIGURAS_TABELAS.csv` — figuras e tabelas planejadas, arquivo-fonte de cada uma, fase, referência e status.

Trabalho futuro possível: se o Nauber preencher a interpretação humana cega (`interpretacao.csv`, hoje vazia), rodar
`python scripts/avaliar_referencia_amostral.py --referencia ouro` (saídas em `eval/referencia_ouro/`) e comparar
humano × IA.
