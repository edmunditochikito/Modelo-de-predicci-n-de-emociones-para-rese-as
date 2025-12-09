import os
import sys
from pathlib import Path

from flask import Flask
from flask_cors import CORS
from flasgger import Swagger

# Añadimos la carpeta raíz al sys.path para poder importar FASE2
CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parents[1]  # carpeta MODELO-DE-PREDICCION
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from FASE3.demo_web.routes.IAmodel import ia_bp  # noqa: E402


def create_app():
    app = Flask(__name__)
    app.secret_key = "cambia-esta-clave"

    # CORS básico (ajusta orígenes en producción)
    CORS(app, resources={r"/*": {"origins": "*"}})

    # Registrar blueprint
    app.register_blueprint(ia_bp)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)
