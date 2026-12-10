"""MapBiomas Fogo (Coleção 5.1; Monitor do Fogo mensal Sentinel-2) — PRODUTO AVALIADO, NUNCA VERDADE.

Regras do benchmark:
- Pode servir como rótulo FRACO de treino (após limpeza por consenso), nunca como referência de teste.
- O Monitor do Fogo restringe o mapeamento a um buffer de 5 km em torno dos focos INPE, por isso a
  referência independente precisa incluir células sem foco.

Duas rotas de acesso:
1) GCS público (download direto documentado pelo MapBiomas). Em 10/12/2026 TODAS as URLs
   documentadas retornaram HTTP 403 (AccessDenied para chamadas anônimas). O leitor abaixo tenta
   a leitura por janela (/vsicurl/) e registra a falha sem inventar dados.
2) Google Earth Engine (assets abaixo) — exige conta GEE autenticada (`earthengine authenticate`)
   e um projeto Cloud registrado (uso não comercial é gratuito). Desde 10/12/2026 funciona com o projeto
   `benchmark-caatinga-cerrado` (registrado como não comercial, nível Comunidade, sem billing).
"""
from __future__ import annotations

GCS_BASE = "https://storage.googleapis.com/mapbiomas-public/initiatives/brasil/collection_10/fire-col5"
GCS_URLS = {
    "annual": GCS_BASE + "/mapbiomas_fire_collection5_annual_burned_v1/burned_area_{year}.tif",
    "monthly": GCS_BASE + "/mapbiomas_fire_collection5_monthly_burned_v1/burned_monthly_{year}.tif",
    "accumulated": GCS_BASE + "/mapbiomas_fire_collection5_accumulated_burned_v1/fire_accumulated_1985_{year}.tif",
}
GEE_ASSETS = {
    "annual": "projects/mapbiomas-public/assets/brazil/fire/collection5_1/mapbiomas_fire_collection51_annual_burned_v1",
    "monthly": "projects/mapbiomas-public/assets/brazil/fire/collection5_1/mapbiomas_fire_collection51_monthly_burned_v1",
    "monitor_monthly": "projects/mapbiomas-public/assets/brazil/fire/monitor/mapbiomas_fire_monthly_burned_v1",
}


def read_window_gcs(product: str, year: int, bounds_wgs84):
    """Tenta ler a janela do GeoTIFF público. Devolve (array, profile) ou levanta RuntimeError com o status."""
    import rasterio
    from rasterio.windows import from_bounds
    url = GCS_URLS[product].format(year=year)
    try:
        with rasterio.open("/vsicurl/" + url) as src:
            win = from_bounds(*bounds_wgs84, transform=src.transform)
            arr = src.read(window=win)
            prof = src.profile.copy(); prof.update(transform=src.window_transform(win), height=arr.shape[1], width=arr.shape[2])
            return arr, prof
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"MapBiomas GCS indisponível ({url}): {e}") from e


DEFAULT_PROJECT = "benchmark-caatinga-cerrado"  # projeto Cloud registrado no EE (uso não comercial, nível Comunidade, sem billing)


def init_ee(project: str | None = None, timeout_s: float = 90.0):
    """ee.Initialize com timeout (sem credencial ele TRAVA em vez de falhar)."""
    import os
    import threading

    import ee
    project = project or os.environ.get("EE_PROJECT") or DEFAULT_PROJECT
    err: list = []
    def _run():
        try:
            ee.Initialize(project=project)
        except Exception as e:  # noqa: BLE001
            err.append(e)
    t = threading.Thread(target=_run, daemon=True); t.start(); t.join(timeout_s)
    if t.is_alive():
        raise TimeoutError(f"ee.Initialize(project={project!r}) não respondeu em {timeout_s}s (credencial ausente?)")
    if err:
        raise err[0]
    return project


def export_gee(product: str, year: int, region_wgs84, out_tif: str, scale: int = 30, month: int | None = None,
               crs: str = "EPSG:4326", project: str | None = None, raw: bool = False):
    """Baixa um recorte pequeno via ee.Image.getDownloadURL (exige credencial EE + projeto registrado).

    product: "annual" (banda burned_area_<ano>, 1 = queimado) ou "monthly" (banda burned_monthly_<ano>, valor = mês 1..12).
    month: se dado, devolve máscara (valor == mês). raw=True devolve o valor original (mês) sem binarizar.
    """
    import ee
    import requests
    init_ee(project)
    img = ee.Image(GEE_ASSETS[product])
    band = f"burned_area_{year}" if product == "annual" else f"burned_monthly_{year}"
    img = img.select(band)
    if month is not None and not raw:
        img = img.eq(month)
    img = img.unmask(0).toUint8()
    url = img.getDownloadURL({"region": ee.Geometry.Rectangle(list(region_wgs84)), "scale": scale,
                              "format": "GEO_TIFF", "crs": crs})
    r = requests.get(url, timeout=300); r.raise_for_status()
    with open(out_tif, "wb") as f:
        f.write(r.content)
    return out_tif
