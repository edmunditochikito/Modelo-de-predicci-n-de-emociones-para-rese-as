import sys
from pathlib import Path

# Añadir raíz al path
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from FASE2.codigo_modelo.ia_logic import predict_text  # noqa: E402


def test_predicciones_basicas():
    assert predict_text("pésimo servicio, muy mala experiencia") <= 2
    assert predict_text("excelente comida, todo estuvo delicioso") >= 4
