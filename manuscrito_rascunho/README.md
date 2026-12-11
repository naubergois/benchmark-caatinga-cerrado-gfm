# manuscrito_rascunho/

Pasta de RASCUNHO do manuscrito: só estrutura, notas em tópicos e o mapa figura/tabela → arquivo de resultado.
Não há texto final. Todos os resultados atuais são **PROVISÓRIOS (prata de alto consenso, NÃO é ouro)**.

- `ESQUELETO.md` — seções do artigo com notas em tópicos.
- `FIGURAS_TABELAS.csv` — figuras e tabelas planejadas, arquivo-fonte de cada uma, fase e status.

Para fechar com o ouro (depois da interpretação cega do Nauber): rodar
`python scripts/run_fase5_auditoria_produtos.py --referencia ouro --rotulos <interpretacao.csv>` e reexecutar as
avaliações das Fases 3–5 contra o ouro; trocar as fontes marcadas como `prata_PROVISORIO` em `FIGURAS_TABELAS.csv`.
