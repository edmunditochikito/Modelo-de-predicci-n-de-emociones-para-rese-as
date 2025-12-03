from flask import Flask
from flask_cors import CORS
from routes.IAmodel import ia_bp

def create_app():
    app = Flask(__name__)
    app.secret_key = "cambia-esta-clave"

    # 🔹 Habilitar CORS para tu front
    CORS(
        app,
        resources={r"/*": {"origins": [
            "http://localhost:7071",
            "https://localhost:7071"
        ]}}
    )
    # Registrar blueprint principal
    app.register_blueprint(ia_bp)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)
