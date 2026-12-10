"""FIRMS (VIIRS S-NPP 375 m e MODIS 1 km) — PRODUTO AVALIADO e fonte de estratificação, nunca verdade.

1) Sem chave: arquivos anuais por país (https://firms.modaps.eosdis.nasa.gov/data/country/...), que
   já incluem dados *standard* (arquivo) para anos fechados.
2) Com chave: API `area/csv` exige MAP_KEY em variável de ambiente FIRMS_MAP_KEY (nunca versionar/imprimir).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

from ..paths import RAW

COUNTRY_URL = "https://firms.modaps.eosdis.nasa.gov/data/country/{sensor}/{year}/{sensor}_{year}_Brazil.csv"
API_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{bbox}/{days}/{date}"
SENSORS = ("viirs-snpp", "modis", "viirs-noaa20", "viirs-noaa21")


def download_country_year(sensor: str, year: int, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or (RAW / "firms"); out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{sensor}_{year}_Brazil.csv"
    if out.exists() and out.stat().st_size > 0:
        return out
    with requests.get(COUNTRY_URL.format(sensor=sensor, year=year), stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return out


def api_area(source: str, bbox_wgs84, date: str, days: int = 10) -> pd.DataFrame:
    """Consulta a API se FIRMS_MAP_KEY existir; caso contrário, levanta erro explicativo."""
    key = os.environ.get("FIRMS_MAP_KEY")
    if not key:
        raise RuntimeError("FIRMS_MAP_KEY ausente: use download_country_year() (arquivo anual por país).")
    bbox = ",".join(f"{v:.5f}" for v in bbox_wgs84)
    url = API_URL.format(key=key, source=source, bbox=bbox, days=days, date=date)
    return pd.read_csv(url)


def read_points(csv: Path, bbox_wgs84=None, start=None, end=None) -> pd.DataFrame:
    df = pd.read_csv(csv, parse_dates=["acq_date"])
    if bbox_wgs84 is not None:
        x0, y0, x1, y1 = bbox_wgs84
        df = df[(df.longitude >= x0) & (df.longitude <= x1) & (df.latitude >= y0) & (df.latitude <= y1)]
    if start is not None:
        df = df[df.acq_date >= pd.Timestamp(start)]
    if end is not None:
        df = df[df.acq_date <= pd.Timestamp(end)]
    return df
