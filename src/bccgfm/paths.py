"""Caminhos padrão do projeto (dados brutos nunca entram no git)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"          # downloads originais (gitignored)
INTERIM = DATA / "interim"  # recortes/cubos intermediários (gitignored)
CHIPS = DATA / "chips"      # chips 256x256 (gitignored)
SITES = DATA / "sites"      # definições de sítios (versionadas)
PILOT = DATA / "pilot"      # manifesto do piloto (versionado, pequeno)
AUX = RAW / "aux"

for _p in (RAW, INTERIM, CHIPS, SITES, PILOT, AUX):
    _p.mkdir(parents=True, exist_ok=True)
