"""Rótulos dos estratos da Fase 2 (bioma x uso do solo x classe de tamanho da evidência automática)."""
BIOME = {1: "Cerrado", 2: "Caatinga"}
UF = {21: "MA", 22: "PI", 23: "CE"}
LU = {1: "natural_florestal", 2: "natural_campestre", 3: "antropico"}
SIZE = {0: "T0_sem_evidencia", 1: "T1_so_foco", 2: "T2_area_lt25ha", 3: "T3_area_25a250ha", 4: "T4_area_ge250ha"}
SUPERCELL = 9  # cada supercélula de ~90 m contém 3x3 unidades de 30 m
CELL_DEG = 0.00026949458523585647  # célula MapBiomas (graus)


def decode(code: int) -> dict:
    code = int(code)
    return {"uf_code": code // 1000, "state": UF[code // 1000], "biome": BIOME[(code // 100) % 10],
            "landuse": LU[(code // 10) % 10], "size_class": SIZE[code % 10]}


def stratum_of(code: int) -> str:
    d = decode(code)
    return f"{d['biome']}|{d['landuse']}|{d['size_class']}"
