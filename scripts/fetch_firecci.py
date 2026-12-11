"""FireCCI51 (MODIS 250 m, 2019-2022) e FireCCIS311 (Sentinel-3 SYN 300 m, 2019-2024) — ESA CCI/CEDA, acesso aberto.

Baixa o produto PIXEL da AREA_2 (América do Sul), meses 6-12 de cada ano, recorta o envelope do domínio e
guarda só as bandas JD (dia juliano da queima) e CL (confiança) em GeoTIFF comprimido:
  data/raw/firecci/<produto>/<YYYYMM>_{JD,CL}.tif
O tar.gz é apagado depois do recorte (retomável: pula meses já recortados). PRODUTO AVALIADO, nunca verdade.
Cobertura verificada no CEDA em 10/12/2026: FireCCI51 2001-2022 (2019: out-dez em new-corrected/);
FireCCIS311 v1.1 2019-2024. 2025 não existe em nenhum dos dois.
"""
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bccgfm.benchmark.domain import BBOX  # noqa: E402
from bccgfm.paths import RAW  # noqa: E402

B = "https://dap.ceda.ac.uk/neodc/esacci/fire/data/burned_area"
PRODUCTS = {
    "FireCCI51": {"years": range(2019, 2023), "dir": B + "/MODIS/pixel/v5.1/compressed/{y}/",
                   "name": "{y}{m:02d}01-ESACCI-L3S_FIRE-BA-MODIS-AREA_2-fv5.1.tar.gz"},
    "FireCCIS311": {"years": range(2019, 2025), "dir": B + "/Sentinel3_SYN/pixel/v1.1/compressed/{y}/",
                     "name": "{y}{m:02d}01-ESACCI-L3S_FIRE-BA-SYN-AREA_2-fv1.1.tar.gz"},
}
MONTHS = range(6, 13)
GDAL = Path(sys.executable).parent  # gdal_translate do rasterio não vem; usamos rasterio


def crop(src_tif: Path, dst: Path):
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open(src_tif) as s:
        w = from_bounds(*BBOX, transform=s.transform).round_offsets().round_lengths()
        a = s.read(1, window=w)
        p = s.profile.copy()
        p.update(height=a.shape[0], width=a.shape[1], transform=s.window_transform(w), compress="deflate",
                 tiled=True, blockxsize=256, blockysize=256, driver="GTiff")
    with rasterio.open(dst, "w", **p) as d:
        d.write(a, 1)


def main():
    for prod, cfg in PRODUCTS.items():
        od = RAW / "firecci" / prod; od.mkdir(parents=True, exist_ok=True)
        for y in cfg["years"]:
            for m in MONTHS:
                tag = f"{y}{m:02d}"
                if (od / f"{tag}_JD.tif").exists() and (od / f"{tag}_CL.tif").exists():
                    print("ok", prod, tag, flush=True); continue
                name = cfg["name"].format(y=y, m=m)
                base = cfg["dir"].format(y=y)
                urls = [base + name]
                if prod == "FireCCI51" and y == 2019 and m >= 10:
                    urls.insert(0, base + "new-corrected/" + name)
                tgz = od / name
                ok = False
                for u in urls:
                    try:
                        with requests.get(u, stream=True, timeout=600) as r:
                            if r.status_code != 200:
                                continue
                            with open(tgz, "wb") as f:
                                for c in r.iter_content(1 << 20):
                                    f.write(c)
                        ok = True; break
                    except Exception as e:  # noqa: BLE001
                        print("erro", u, e, flush=True)
                if not ok:
                    print("FALHA", prod, tag, flush=True); continue
                tmp = od / f"_tmp_{tag}"; tmp.mkdir(exist_ok=True)
                with tarfile.open(tgz) as t:
                    members = [mm for mm in t.getmembers() if re.search(r"-(JD|CL)\.tif$", mm.name)]
                    t.extractall(tmp, members=members, filter="data")
                for band in ("JD", "CL"):
                    f = next(tmp.rglob(f"*-{band}.tif"))
                    crop(f, od / f"{tag}_{band}.tif")
                subprocess.run(["rm", "-rf", str(tmp)]); tgz.unlink()
                print("ok", prod, tag, flush=True)


if __name__ == "__main__":
    main()
