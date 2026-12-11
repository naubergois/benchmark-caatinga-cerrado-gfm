"""Console Python do QGIS: abre os rasters de uma unidade e dá zoom no plot.

Uso (QGIS > Complementos > Terminal Python):
    exec(open('/CAMINHO/pacote_interpretacao/qgis/abrir_unidade.py').read())
    abrir('U0001')          # ou abrir('R0001') dentro de reinterpretacao_15pct/
Camadas: pré/pós em cor natural e falsa-cor SWIR, dNBR, plot de 30 m e focos FIRMS (do GeoPackage).
"""
import os

from qgis.core import QgsProject, QgsRasterLayer, QgsVectorLayer  # noqa: F401

try:
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    BASE = os.path.expanduser("~/Projetos/benchmark-caatinga-cerrado-gfm/data/reference/benchmark/pacote_interpretacao")


def abrir(uid, base=None):
    base = base or BASE
    prj = QgsProject.instance()
    for lyr in list(prj.mapLayers().values()):
        if lyr.name().startswith("unid_"):
            prj.removeMapLayer(lyr.id())
    rd = os.path.join(base, "rasters", uid)
    for nm in ("dnbr", "pre_tc", "pre_fc", "pos_tc", "pos_fc"):
        lyr = QgsRasterLayer(os.path.join(rd, nm + ".tif"), f"unid_{uid}_{nm}")
        prj.addMapLayer(lyr)
    gp = os.path.join(base, "interpretacao.gpkg")
    for layer in ("focos_firms_pre_pos", "plots_30m"):
        v = QgsVectorLayer(f"{gp}|layername={layer}", f"unid_{uid}_{layer}", "ogr")
        v.setSubsetString(f"\"id\" = '{uid}'" if layer == "plots_30m" else f"\"id_unidade\" = '{uid}'")
        prj.addMapLayer(v)
        if layer == "plots_30m" and v.featureCount():
            from qgis.utils import iface
            ext = v.extent(); ext.grow(0.004)
            iface.mapCanvas().setExtent(iface.mapCanvas().mapSettings().layerToMapCoordinates(v, ext))
            iface.mapCanvas().refresh()
