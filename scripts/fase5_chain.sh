#!/bin/zsh
# Fase 5: um processo por modelo × split (memória MPS liberada entre execuções). Retomável.
cd "$(dirname $0)/.."
A=(--emin 10 --emax 40 --min-steps 120 --bs 16 --rank 8 --threads 2)
for S in S1 S4; do for M in aef_logreg clay_lora prithvi_lora; do
  caffeinate -i .venv/bin/python scripts/run_fase5_conformal.py --models $M --splits $S $A; echo "fim $M $S exit=$? $(date)"
done; done
echo "FIM_FASE5_CONFORMAL $(date)"
