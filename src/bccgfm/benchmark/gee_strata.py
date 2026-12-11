"""Imagem de ESTRATOS da Fase 2, calculada no Earth Engine (servidor; projeto não comercial, sem billing).

População (por ano y = 2019..2025): todas as células de 30 m da grade MapBiomas (EPSG:4326, 0,00026949°)
dentro do domínio UF∩bioma, excluindo água, área urbana, mineração, aquicultura e não vegetado (MapBiomas
Cobertura Col. 10, ano y-1; 2025 usa 2024). Intervalo de referência do ano: 1/jul a 30/nov.

Estrato h = bioma x uso do solo x classe de tamanho da EVIDÊNCIA AUTOMÁTICA (produtos avaliados, nunca verdade):
  bioma: 1 Cerrado, 2 Caatinga
  uso (MapBiomas y-1): 1 natural florestal/savânica (3,4,5,6,49), 2 natural campestre/não florestal
       (11,12,13,29,32,50), 3 antrópico agropecuário (9,15,18-21,35,36,39-41,46-48,62)
  tamanho (evidência de área E = MapBiomas Fogo mensal jul-nov  OU  MCD64A1 jul-nov  OU  dNBR S2 >= DNBR_THR = 0,20, composição mediana a 90 m):
       0 sem evidência e sem foco; 1 só foco FIRMS/VIIRS (<= ~1 km, jul-nov) sem evidência de área;
       2 E em mancha < 25 ha; 3 E em mancha 25-250 ha; 4 E em mancha >= 250 ha
  A mancha é medida por connectedPixelCount (8-conectado): < 25 ha a 30 m (278 px); >= 250 ha a 90 m
  (309 px após agregação por máximo), por isso as classes de tamanho são APROXIMADAS (servem só para estratificar).
Código da célula: uf*1000 + bioma*100 + uso*10 + tamanho (a UF não é estrato; entra só para alocação e splits).

FireCCI NÃO entra na estratificação (não há FireCCI 2023-2025 e o S311 não está no EE): ele vota só na
pré-rotulagem e é avaliado contra o ouro como os demais produtos.
"""
from __future__ import annotations

import ee

from .domain import ee_domain_image

MB_FIRE = "projects/mapbiomas-public/assets/brazil/fire/collection5_1/mapbiomas_fire_collection51_monthly_burned_v1"
MB_LULC = "projects/mapbiomas-public/assets/brazil/lulc/collection10/mapbiomas_brazil_collection10_coverage_v2"
DNBR_THR = 0.20  # 0,10 marcava ~50% das unidades sem evidência (fenologia da estação seca); ver PROTOCOLO §11
PRE_WIN = ("06-01", "07-15")
POST_WIN = ("10-15", "11-30")
SEASON = ("07-01", "12-01")  # [1/jul, 1/dez)

LU_FOREST = [3, 4, 5, 6, 49]
LU_NONFOREST = [11, 12, 13, 29, 32, 50]
LU_AGRO = [9, 15, 18, 19, 20, 21, 35, 36, 39, 40, 41, 46, 47, 48, 62]


def grid():
    """Projeção da grade MapBiomas (30 m em graus)."""
    return ee.Image(MB_FIRE).select(0).projection()


def landuse(year: int):
    y = min(max(year - 1, 1985), 2024)
    c = ee.Image(MB_LULC).select(f"classification_{y}")
    lu = (c.remap(LU_FOREST, [1] * len(LU_FOREST), 0)
          .add(c.remap(LU_NONFOREST, [2] * len(LU_NONFOREST), 0))
          .add(c.remap(LU_AGRO, [3] * len(LU_AGRO), 0)))
    return lu.rename("lu").toInt8(), c.rename("lulc_class")


def s2_nbr(start, end):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate(start, end)
          .linkCollection(cs, ["cs_cdf"]))
    def f(im):
        m = im.select("cs_cdf").gte(0.6).And(im.select("SCL").remap([4, 5, 6, 7, 11], [1] * 5, 0))
        n = im.normalizedDifference(["B8A", "B12"]).rename("nbr")
        return n.updateMask(m)
    return s2.map(f).median()


def evidence(year: int):
    y = str(year)
    s0, s1 = f"{y}-{SEASON[0]}", f"{y}-{SEASON[1]}"
    mbm = ee.Image(MB_FIRE).select(f"burned_monthly_{year}").unmask(0)
    mb = mbm.gte(7).And(mbm.lte(11)).rename("mb")
    mcd = (ee.ImageCollection("MODIS/061/MCD64A1").filterDate(s0, s1).select("BurnDate")
           .max().unmask(0).gt(0).rename("mcd"))
    pre = s2_nbr(f"{y}-{PRE_WIN[0]}", f"{y}-{PRE_WIN[1]}").rename("nbr_pre")
    post = s2_nbr(f"{y}-{POST_WIN[0]}", f"{y}-{POST_WIN[1]}").rename("nbr_post")
    dnbr = pre.subtract(post).rename("dnbr")
    spec = dnbr.gte(DNBR_THR).unmask(0).rename("spec")
    vnp = (ee.ImageCollection("NASA/VIIRS/002/VNP14A1").filterDate(s0, s1).select("FireMask")
           .map(lambda i: i.gte(7)).max())
    mod = ee.ImageCollection("FIRMS").filterDate(s0, s1).select("T21").map(lambda i: i.gt(0)).max()
    vproj = ee.ImageCollection("NASA/VIIRS/002/VNP14A1").first().select("FireMask").projection()
    foc = (vnp.unmask(0).Or(mod.unmask(0).reproject(vproj)).reproject(vproj)
           .focalMax(1, "square", "pixels").reproject(vproj).rename("firms"))  # vizinhança 3x3 de 1 km
    return mb, mcd, spec, dnbr, pre, post, foc


def frame_proj():
    """Grade do QUADRO de estratificação: supercélulas de 3x3 células MapBiomas (~90 m), aninhadas na grade de 30 m."""
    return grid().scale(3, 3)


def strata_image(year: int):
    """Código do estrato por SUPERCÉLULA de ~90 m (cada unidade de 30 m herda o código da supercélula).

    Bandas: code (int16) + auxiliares (int16; dnbr/nbr x1000) avaliados na escala de 90 m.
    """
    fp = frame_proj()
    dom = ee_domain_image().reproject(fp)
    lu, lulc = landuse(year)
    lu = lu.reduceResolution(ee.Reducer.mode(), maxPixels=16).reproject(fp)
    lulc = lulc.reduceResolution(ee.Reducer.mode(), maxPixels=16).reproject(fp)
    mb, mcd, spec, dnbr, pre, post, foc = evidence(year)
    mb = mb.reduceResolution(ee.Reducer.max(), maxPixels=16).reproject(fp)
    E = mb.Or(mcd.reproject(fp)).Or(spec.reproject(fp)).reproject(fp)
    cc = E.selfMask().connectedPixelCount(320, True).unmask(0).reproject(fp)
    foc = foc.reproject(fp)
    size = (ee.Image(0).where(foc.eq(1), 1)
            .where(E.eq(1), 3)
            .where(E.eq(1).And(cc.lt(31)), 2)
            .where(E.eq(1).And(cc.gte(309)), 4)).reproject(fp)
    valid = lu.gt(0).And(dom.select("uf").gt(0))
    code = (dom.select("uf").toInt16().multiply(1000).add(dom.select("biome").multiply(100))
            .add(lu.multiply(10)).add(size)).updateMask(valid).rename("code").toInt16()
    aux = ee.Image.cat([mb.rename("mb_ee"), mcd.reproject(fp).rename("mcd_ee"), spec.reproject(fp).rename("spec_ee"),
                        foc.rename("firms_ee"), lulc]).toInt16()
    sp = ee.Image.cat([dnbr, pre, post]).reproject(fp).multiply(1000).round().toInt16()
    return code.addBands(aux).addBands(sp).reproject(fp)
