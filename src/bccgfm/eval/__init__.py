"""Módulo de avaliação: métricas por classe de tamanho, estimador de área de Olofsson, ECE e conformal estratificado.
Toda avaliação usa SOMENTE a referência ouro (amostra probabilística interpretada às cegas)."""
from .metrics import SIZE_CLASSES_HA, confusion, f1_iou, per_size_class  # noqa: F401
from .olofsson import stratified_area_estimate  # noqa: F401
from .calibration import ece, reliability_table  # noqa: F401
from .conformal import StratifiedConformal  # noqa: F401
