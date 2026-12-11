"""FIRMS 2019-2025 (VIIRS S-NPP 375 m, VIIRS NOAA-20 375 m, MODIS 1 km), CSV anual por país, sem chave.

Retomável: cada (sensor, ano) vira data/raw/firms/domain/<sensor>_<ano>.parquet (só pontos no envelope do
domínio, meses 5-12). O CSV nacional é apagado depois do recorte (exceto os de 2024 do piloto).
PRODUTO AVALIADO / apoio ao intérprete, nunca verdade.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.acquisition.firms import download_country_year  # noqa: E402
from bccgfm.benchmark.domain import BBOX, YEARS  # noqa: E402
from bccgfm.paths import RAW  # noqa: E402

out = RAW / "firms" / "domain"; out.mkdir(parents=True, exist_ok=True)
for year in YEARS:
    for sensor in ("viirs-snpp", "viirs-noaa20", "modis"):
        if sensor == "viirs-noaa20" and year < 2020:
            continue
        pq = out / f"{sensor}_{year}.parquet"
        if pq.exists():
            print("ok", pq.name, flush=True); continue
        try:
            csv = download_country_year(sensor, year)
        except Exception as e:  # noqa: BLE001
            print("FALHA", sensor, year, e, flush=True); continue
        df = pd.read_csv(csv, low_memory=False)
        x0, y0, x1, y1 = BBOX
        df = df[(df.longitude.between(x0, x1)) & (df.latitude.between(y0, y1))].copy()
        df["acq_date"] = pd.to_datetime(df.acq_date)
        df = df[df.acq_date.dt.month >= 5]
        keep = [c for c in ["latitude", "longitude", "acq_date", "acq_time", "satellite", "instrument", "confidence",
                            "frp", "daynight", "type", "bright_ti4", "brightness"] if c in df]
        df[keep].assign(sensor=sensor).to_parquet(pq, index=False)
        print("ok", pq.name, len(df), flush=True)
        if year != 2024:
            csv.unlink()
