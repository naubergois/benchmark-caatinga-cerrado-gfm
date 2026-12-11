#!/bin/zsh
# Fase 4: um processo por modelo × split (libera memória MPS entre execuções; o processo único chegou a 14 GB e travou em swap).
# Ordem: S1+S4 para todos os modelos, depois S3 (se houver tempo). Retomável: reexecutar pula runs já gravados.
cd "$(dirname $0)/.."
A=(--emin 10 --emax 40 --min-steps 120 --bs 16 --rank 8 --threads 2)
for S in S1 S4; do for M in aef_logreg terramind_lora clay_lora unet_scratch prithvi_lora; do
  caffeinate -i .venv/bin/python scripts/run_fase4_eficiencia.py --models $M --splits $S $A; echo "fim $M $S exit=$? $(date)"
done; done
echo "FIM_S1S4 $(date)"
if [[ -z "$SKIP_S3" ]]; then for M in aef_logreg terramind_lora clay_lora unet_scratch prithvi_lora; do
  caffeinate -i .venv/bin/python scripts/run_fase4_eficiencia.py --models $M --splits S3 $A; echo "fim $M S3 exit=$? $(date)"
done; echo "FIM_S3 $(date)"; fi
