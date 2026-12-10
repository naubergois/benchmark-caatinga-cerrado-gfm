# Experimentos

- `splits/`: S1 espacial em blocos, S2 temporal (≤2022 vs 2023–2025), S3 inter-bioma Cerrado↔Caatinga, S4 leave-one-state-out.
- `label_efficiency/`: curvas com 1, 5, 10, 25 e 100% dos rótulos de treino (3 sementes).
- Matriz: modelo × regime (zero-shot, decoder, LoRA, full FT, aleatório) × split × fração de rótulo.
- **Toda métrica final usa só a referência ouro.** Rótulos prata só treinam.
- Nada de treino pesado na Fase 1. Rodadas pesadas só depois de estimar custo (ver `eval/tabela_custo.csv`).
