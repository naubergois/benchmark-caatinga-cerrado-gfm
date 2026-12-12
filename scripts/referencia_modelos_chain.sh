#!/bin/zsh
# Predições nas 600 unidades ouro: um processo por modelo (memória MPS liberada entre execuções). Retomável.
cd "$(dirname $0)/.."
A=(--emin 10 --emax 40 --min-steps 120 --bs 16 --rank 8 --threads 2 --budgets ${BUDGETS:-all,200,100,50,25})
for M in ${=MODELS:-dnbr unet_scratch terramind_lora clay_lora prithvi_lora aef_logreg}; do
  caffeinate -i .venv/bin/python scripts/run_modelos_unidades_ouro.py --models $M $A; echo "fim $M exit=$? $(date)"
done
echo "FIM_MODELOS_OURO $(date)"
